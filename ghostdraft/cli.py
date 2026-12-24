"""ghostdraft: Claude plans and assembles the text; a base language model supplies most of the wording.

Typical use: `ghostdraft warm` once, then `ghostdraft construction "task" -o out.md` or `ghostdraft paraphrase source.md -o out.md`.
Each run is also saved to runs/<timestamp>/: start at its README.md. runs/README.md lists them all.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

from . import account, codex, optional, report
from .prompts import build_system_prompt
from .splice import Spliced, broken_words, locate_spans, own_words, render_ansi, sample_path, splice

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("GHOSTDRAFT_HOME") or ROOT).expanduser()  # where .env and runs/ live
ENV_FILE = HOME / ".env"
RUNS = HOME / "runs"
DEFAULT_MODEL = "claude-opus-5-5"

# The construction loop's settings. `paraphrase` runs the same loop, so it takes them from here too.
COPY, BUDGET, EFFORT, TAGS = 0.75, 30, "xhigh", "offset"
TOP_P, MIN_P = 0.95, 0.0

load_dotenv(ENV_FILE)


def log(msg: str, dim: bool = False) -> None:
    print(f"\x1b[2m{msg}\x1b[0m" if dim else msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- base model client

class BaseLM:
    def __init__(self, run: str | None = None) -> None:
        """`run` names the piece, so that a gateway counts all its draws as one."""
        self.url = os.environ.get("GHOSTDRAFT_BASE_URL", "").rstrip("/")
        self.key = os.environ.get("GHOSTDRAFT_API_KEY", "")
        if not self.url or not self.key:
            sys.exit(f"GHOSTDRAFT_BASE_URL / GHOSTDRAFT_API_KEY missing from {ENV_FILE}. See the setup steps in the README.")
        self.http = httpx.AsyncClient(
            base_url=self.url,
            headers={"Authorization": f"Bearer {self.key}", **({"X-Ghostdraft-Run": run} if run else {})},
            timeout=httpx.Timeout(1200, connect=60),  # first call may wait for a cold GPU
            follow_redirects=True,  # Modal answers 303 while a container is still booting
        )
        self.top_p, self.min_p = TOP_P, MIN_P

    async def warm(self) -> float:
        t = time.time()
        r = await self.http.get("/v1/models")
        r.raise_for_status()
        return time.time() - t

    async def complete(self, prompt: str, n: int, temperature: float, max_tokens: int) -> list[str]:
        body = {"model": "base", "prompt": prompt, "n": n, "temperature": temperature,
                "top_p": self.top_p, "max_tokens": max_tokens}
        if self.min_p:  # a vLLM extension: other servers may not know it
            body["min_p"] = self.min_p
        r = await self.http.post("/v1/completions", json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"base model HTTP {r.status_code}: {r.text[:400]}")
        return [c["text"] for c in r.json()["choices"]]


# ---------------------------------------------------------------- orchestrator (shared by construction and paraphrase)

@dataclass
class Job:
    """One orchestrated run. `construction` and `paraphrase` differ only in what they put here."""
    run_dir: Path
    task: str
    system_prompt: str
    model: str
    effort: str
    budget: int
    copy: float
    tags: str
    verbose: bool = False
    show: bool = False
    context_files: list[tuple[int, str]] = field(default_factory=list)
    exclude: frozenset[int] = frozenset()
    temperature: float | None = None  # None: the planner chooses it for each draw
    top_p: float = TOP_P
    min_p: float = MIN_P
    meta: dict = field(default_factory=dict)  # extra fields for meta.json
    check_prompt: Callable[[str], str | None] | None = None  # reason to refuse a sample prompt
    check_text: Callable[[Spliced], list[str]] | None = None  # extra lines for check_copy_rate
    block_submit: Callable[[str, bool], str | None] | None = None  # (text, samples spent) -> reason to refuse
    review: Callable[[str, int], Awaitable[str | None]] | None = None  # last check, by a model: (text, calls left)
    min_copy: float | None = None  # hard floor on the copy rate: submit refuses anything below it
    extra_budget: int = 0  # sample calls allowed past `budget` while the min_copy floor is not yet met
    on_finish: Callable[[dict, Spliced | None], None] | None = None  # add to meta, write files
    out: Path | None = None  # also save the final text here


def new_run_dir(task: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp, k = datetime.now().strftime("%Y%m%d-%H%M%S"), 1
    while True:  # two runs may start in the same second: the second one gets a -2
        run_dir = RUNS / (stamp if k == 1 else f"{stamp}-{k}")
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            k += 1
    (run_dir / "samples").mkdir()
    (run_dir / report.DATA).mkdir()
    (run_dir / "task.md").write_text(task, encoding="utf-8")
    sample_path(run_dir / "samples", 1).write_text(task, encoding="utf-8")
    return run_dir


def out_path(out: str | None) -> Path | None:
    """Check -o before anything is spent: the folder must exist, and nothing is ever overwritten."""
    if not out:
        return None
    p = Path(out).expanduser().resolve()
    if p.exists():
        sys.exit(f"-o: {p} already exists. Choose another name.")
    if not p.parent.is_dir():
        sys.exit(f"-o: the folder {p.parent} does not exist.")
    return p


def save_out(out: Path | None, text: str) -> None:
    if out is None:
        return
    try:
        with out.open("x", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")
        log(f"saved: {out}")
    except OSError as e:  # the text is on stdout and in the run folder as well
        log(f"warning: could not save to {out}: {e}")


def resolve_model(model: str | None, backend: str | None, claude_default: str = DEFAULT_MODEL) -> str:
    """The orchestrator's model. It also decides what runs it: Claude, or Codex on a ChatGPT login.
    Without --model or --backend, a run started from inside Codex uses Codex."""
    backend = backend or os.environ.get("GHOSTDRAFT_BACKEND")
    if not model:
        backend = backend or ("codex" if os.environ.get("CODEX_THREAD_ID") else "claude")
        if backend not in ("claude", "codex"):
            sys.exit(f"GHOSTDRAFT_BACKEND must be claude or codex, not {backend!r}.")
        return codex.DEFAULT_MODEL if backend == "codex" else claude_default
    if backend and (backend == "codex") != codex.handles(model):
        sys.exit(f"--model {model} does not run on the {backend} backend.")
    return model


def subscription_login(model: str) -> None:
    if codex.handles(model):
        try:
            codex.find_codex()
        except RuntimeError as e:
            sys.exit(str(e))
    elif os.environ.pop("ANTHROPIC_API_KEY", None):
        log("note: ANTHROPIC_API_KEY ignored; running on your Claude subscription login.")


def _num(v, cast, default):
    """Tool arguments sometimes arrive as strings ("6"); coerce them, falling back to the default."""
    try:
        return cast(v) if v is not None else default
    except (TypeError, ValueError):
        return default


async def construction(args: argparse.Namespace) -> None:
    out = out_path(args.out)
    task = Path(args.file).read_text(encoding="utf-8") if args.file else args.task
    if not task:
        sys.exit("Give a task as an argument or with -f FILE.")
    args.model = resolve_model(args.model, args.backend)
    subscription_login(args.model)
    account.require_credit()
    run_dir = new_run_dir(task)
    context_files: list[tuple[int, str]] = []
    for i, p in enumerate(args.context or [], start=2):
        sample_path(run_dir / "samples", i).write_text(Path(p).read_text(encoding="utf-8"), encoding="utf-8")
        context_files.append((i, Path(p).name))
    system_prompt = build_system_prompt(args.copy, args.budget, context_files, brief=args.brief, tags=args.tags)
    await orchestrate(Job(
        run_dir=run_dir, task=task, system_prompt=system_prompt, model=args.model, effort=args.effort,
        budget=args.budget, copy=args.copy, tags=args.tags, verbose=args.verbose, show=args.show,
        context_files=context_files, exclude=frozenset({1}) if args.brief else frozenset(),
        temperature=args.temperature, top_p=args.top_p, min_p=args.min_p,
        meta={"mode": "construction", "brief": args.brief}, out=out,
    ))


async def orchestrate(job: Job) -> None:
    from claude_agent_sdk import (
        AssistantMessage, ClaudeAgentOptions, PermissionResultAllow, PermissionResultDeny,
        ResultMessage, TextBlock, ToolUseBlock, create_sdk_mcp_server, query, tool,
    )

    run_dir, task, context_files = job.run_dir, job.task, job.context_files
    samples = run_dir / "samples"
    prompt_ids = {1} | {gid for gid, _ in context_files}
    exclude = job.exclude

    lm = BaseLM(uuid.uuid4().hex)
    lm.top_p, lm.min_p = job.top_p, job.min_p
    st = {"next": 2 + len(context_files), "calls": 0, "drawn": 0, "final": None, "draft": None,
          "locate_calls": 0, "located_spans": 0, "check_calls": 0, "refused_prompts": 0,
          "prompt_of": {},  # gen -> the prompt it continued (for the prompt-echo rule in splice)
          "last_rate": None, "floor_refusals": 0}
    warm_task = asyncio.create_task(lm.warm())  # boot the GPU while Opus reads the task

    def ok(text: str) -> dict:
        return {"content": [{"type": "text", "text": text}]}

    def err(text: str) -> dict:
        return {"content": [{"type": "text", "text": text}], "is_error": True}

    sample_schema = {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "Text for the base model to continue."},
        "n": {"type": "integer", "minimum": 1, "maximum": 8, "description": "Samples to draw (default 4)."},
        "temperature": {"type": "number", "minimum": 0.7, "maximum": 1.5, "description": "Default 1.05."},
        "max_tokens": {"type": "integer", "minimum": 16, "maximum": 700, "description": "Default 300."},
    }, "required": ["prompt"]}
    fixed = ""
    if job.temperature is not None:  # the user's choice: the planner cannot change it
        del sample_schema["properties"]["temperature"]
        fixed = f" The user has fixed the temperature at {job.temperature} for every draw of this run."

    def limit() -> int:
        """Sample calls allowed: the budget, plus the extension while a min_copy floor is unmet."""
        unmet = job.min_copy is not None and (st["last_rate"] is None or st["last_rate"] < job.min_copy)
        return job.budget + (job.extra_budget if unmet else 0)

    def floor_line(rate: float) -> str:
        if job.min_copy is None:
            return ""
        if rate >= job.min_copy:
            return f"copy floor {job.min_copy:.0%} (hard): met.\n"
        return (f"copy floor {job.min_copy:.0%} (hard): NOT met, {job.min_copy - rate:.1%} short. submit refuses this "
                "draft. Replace your own words with base-model wording (draw more, or cut a sentence of yours "
                "that the brief does not need).\n")

    @tool("sample", "Draw continuations of `prompt` from the base model. Returns each sample's id and text; "
          "each is also saved to samples/gen_NNNN.txt. Only the continuation is saved, never the prompt." + fixed,
          sample_schema)
    async def t_sample(a: dict) -> dict:
        prompt = a["prompt"]
        if st["calls"] >= limit():
            if job.min_copy is not None and limit() > job.budget:
                return err(f"Sample budget of {limit()} calls (including the extension for the "
                           f"{job.min_copy:.0%} floor) is used up. Reach the floor with what you have, by "
                           "replacing your own words with base-model wording, and submit.")
            return err(f"Sample budget of {job.budget} calls is used up. Assemble and submit.")
        if job.check_prompt and (why := job.check_prompt(prompt)):
            st["refused_prompts"] += 1
            log(f"  sample refused: the prompt {why}", dim=True)
            return err(f"Not sampled, no budget used: the prompt {why}")
        st["calls"] += 1
        n, temp, mx = _num(a.get("n"), int, 4), _num(a.get("temperature"), float, 1.05), \
            _num(a.get("max_tokens"), int, 300)
        if job.temperature is not None:
            temp = job.temperature
        log(f"  sample #{st['calls']}  n={n} T={temp} max={mx}  «{prompt[-70:].strip()!s}»", dim=True)
        try:
            got = await lm.complete(prompt, n, temp, mx)
        except Exception as e:  # noqa: BLE001 - the planner is told and can draw again
            st["calls"] -= 1
            return err(f"Sampling failed: {e}")
        parts = []
        for text in got:
            if not text.strip():
                continue
            gid = st["next"]
            st["next"] += 1
            st["drawn"] += 1
            sample_path(samples, gid).write_text(text, encoding="utf-8")
            st["prompt_of"][gid] = prompt
            parts.append(f"=== gen={gid} ({len(text)} chars) ===\n{text}")
        if not parts:
            parts.append("(all samples empty; re-draw)")
        left = limit() - st["calls"]
        note = " (in the extension for the copy floor)" if st["calls"] > job.budget else ""
        return ok("\n\n".join(parts) + f"\n\n[{left} sample calls left{note}]")

    @tool("locate", "Find the exact character offsets of one or more passages and get a ready <copy> tag for "
          "each. Pass every span of your draft in ONE call. A passage that is not found verbatim is reported "
          "on its own line; the others still get their tags.", {
              "type": "object",
              "properties": {
                  "spans": {
                      "type": "array", "minItems": 1, "maxItems": 60,
                      "items": {
                          "type": "object",
                          "properties": {
                              "gen": {"type": "integer", "description": "Sample id (the N of gen_N)."},
                              "text": {"type": "string", "description": "Exact passage, verbatim."},
                          },
                          "required": ["gen", "text"],
                      },
                  },
              },
              "required": ["spans"],
          })
    async def t_locate(a: dict) -> dict:
        spans = a.get("spans") or ([{"gen": a["gen"], "text": a["text"]}] if "gen" in a else [])
        if not spans:
            return err("Pass `spans`: a list of {gen, text} pairs.")
        report, found = locate_spans(samples, spans)
        st["locate_calls"] += 1
        st["located_spans"] += len(spans)
        log(f"  locate: {found}/{len(spans)} spans found", dim=True)
        return ok(report)

    @tool("check_copy_rate", "Splice a draft and report its copy rate and the assembled text.", {"draft": str})
    async def t_check(a: dict) -> dict:
        st["check_calls"] += 1
        sp = splice(a["draft"], samples, exclude, st["prompt_of"])
        log(f"  check: {sp.copy_rate:.0%} copied, {sp.tokens} tokens"
            + (f", {len(sp.errors)} bad tags" if sp.errors else ""), dim=True)
        st["last_rate"] = sp.copy_rate
        msg = f"copy rate: {sp.copy_rate:.1%} of {sp.tokens} tokens (target {job.copy:.0%})\n" + floor_line(sp.copy_rate)
        if sp.errors:
            msg += "ERRORS:\n" + "\n".join(sp.errors) + "\n"
        if broken := broken_words(sp, samples):
            msg += "BROKEN WORDS (submit refuses these; correct the offsets):\n" + "\n".join(broken) + "\n"
        if sp.echoed:
            msg += (f"{sp.echoed} tokens of the copied spans repeat 6+ words of the prompt that produced them "
                    "(your notes or frame), so they count as your own words.\n")
        if job.check_text:
            msg += "".join(line + "\n" for line in job.check_text(sp))
        return ok(msg + "\n--- assembled text ---\n" + sp.text)

    @tool("submit", "Submit the final draft (with <copy> tags). Rejected if any tag fails to resolve.", {"draft": str})
    async def t_submit(a: dict) -> dict:
        sp = splice(a["draft"], samples, exclude, st["prompt_of"])
        if sp.errors:
            return err("Not submitted; fix these tags first:\n" + "\n".join(sp.errors))
        if broken := broken_words(sp, samples):
            return err("Not submitted; these spans leave half a word, so correct their offsets:\n" + "\n".join(broken))
        st["last_rate"] = sp.copy_rate
        if job.min_copy is not None and sp.copy_rate < job.min_copy:
            st["floor_refusals"] += 1
            left = limit() - st["calls"]
            log(f"  submit refused: {sp.copy_rate:.1%} copied, floor {job.min_copy:.0%}", dim=True)
            return err(f"Not submitted: {sp.copy_rate:.1%} of the tokens come from the base model, and this run "
                       f"requires at least {job.min_copy:.0%}. This floor is absolute. Replace your own words with "
                       "base-model wording" + (f" ({left} sample calls left)" if left > 0 else
                                               ", or cut sentences of yours the brief does not need")
                       + ", then submit again.")
        why = job.block_submit(sp.text, st["calls"] >= limit()) if job.block_submit else None
        if why:
            return err(f"Not submitted: {why}")
        if job.review and (why := await job.review(sp.text, max(limit() - st["calls"], 0))):
            return err(f"Not submitted yet. {why}")
        st["final"], st["draft"] = sp, a["draft"]
        return ok(f"Submitted ({sp.copy_rate:.1%} copied). You are done; end your turn now.")

    server = create_sdk_mcp_server("ghostdraft", tools=[t_sample, t_locate, t_check, t_submit])

    async def guard(tool_name: str, inp: dict, _ctx) -> PermissionResultAllow | PermissionResultDeny:
        if tool_name in ("Read", "Grep", "Glob"):
            target = inp.get("file_path") or inp.get("path") or "."
            resolved = (run_dir / target).resolve()
            if resolved == run_dir.resolve() or run_dir.resolve() in resolved.parents:
                return PermissionResultAllow()
            return PermissionResultDeny(message="Only files inside the working directory are readable.")
        return PermissionResultDeny(message=f"{tool_name} is not available here.")

    (run_dir / "system_prompt.md").write_text(job.system_prompt, encoding="utf-8")
    options = ClaudeAgentOptions(
        model=job.model,
        effort=job.effort,
        # adaptive is the model's default; "summarized" only makes the thinking text visible in the trajectory
        thinking={"type": "adaptive", "display": "summarized"},
        system_prompt=job.system_prompt,
        tools=["Read", "Grep", "Glob"],
        mcp_servers={"ghostdraft": server},
        strict_mcp_config=True,  # never load the user's own MCP servers
        setting_sources=[],      # no CLAUDE.md / user settings leak into the orchestrator
        skills=[],
        allowed_tools=[f"mcp__ghostdraft__{n}" for n in ("sample", "locate", "check_copy_rate", "submit")],
        can_use_tool=guard,
        cwd=str(run_dir),
        max_turns=125,
    )

    log(f"ghostdraft {job.meta.get('mode', 'construction')} · {job.model} ({job.effort}) + TildeOpen-30B · "
        f"target {job.copy:.0%} copied · {job.tags} tags · run {run_dir.name}")
    t0, result, stop = time.time(), None, None
    results: list = []  # one ResultMessage per query (two when a floor run is asked to submit again)
    events = report.EventLog(run_dir / report.DATA / "events.jsonl", t0)
    events.add("prompt", text=task)

    def finish() -> None:
        """Write meta, the raw transcript and the markdown reports, whether or not the run submitted."""
        sp = st["final"]
        steps = report.build_steps(report.load_events(run_dir))[1]
        from_base = 0 if sp is None else sum(
            len(s.text) for s in sp.segments if s.source is not None and s.source not in prompt_ids)
        meta = {
            "run": run_dir.name, "started": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
            "submitted": sp is not None, "stop": stop or getattr(result, "subtype", None),
            "mode": "construction",
            "model": job.model, "effort": job.effort, "base_model": "TildeAI/TildeOpen-30b",
            "backend": "codex" if on_codex else "claude",
            "tags": job.tags, "brief": 1 in exclude, "budget": job.budget,
            "context_files": [{"gen": g, "name": n} for g, n in context_files],
            "thinking_display": "summarized",
            "temperature": job.temperature, "top_p": job.top_p, "min_p": job.min_p,
            "copy_target": job.copy,
            "copy_rate": None if sp is None else round(sp.copy_rate, 4), "tokens": None if sp is None else sp.tokens,
            "echoed_tokens": None if sp is None else sp.echoed,
            "own_words": None if sp is None else own_words(sp, exclude),
            "chars_from_base_model": from_base, "chars_total": None if sp is None else len(sp.text),
            "sample_calls": st["calls"], "samples_drawn": st["drawn"],
            "locate_calls": st["locate_calls"], "located_spans": st["located_spans"], "check_calls": st["check_calls"],
            # A resumed session (floor nudge) reports turns per query but cost cumulatively for the session
            # (measured 2026-12-12: turns 8 + 11, cost 0.199 then 0.486 ≈ whole session), so: sum vs last.
            "steps": len(steps), "turns": sum(r.num_turns or 0 for r in results) if results else None,
            "api_equivalent_cost_usd": getattr(result, "total_cost_usd", None),
            "seconds": round(time.time() - t0),
            "session_id": getattr(result, "session_id", None),
        }
        meta.update(job.meta)
        if job.check_prompt:
            meta["refused_prompts"] = st["refused_prompts"]
        if job.min_copy is not None:
            meta.update(min_copy=job.min_copy, extra_budget=job.extra_budget, floor_refusals=st["floor_refusals"],
                        nudged=st.get("nudged", False), result_costs=[r.total_cost_usd for r in results],
                        min_copy_met=None if sp is None else sp.copy_rate >= job.min_copy)
        if job.on_finish:
            job.on_finish(meta, sp)
        (run_dir / report.DATA / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
        if report.save_transcript(run_dir, meta["session_id"]):
            report.patch_usage(run_dir)
        report.render_run(run_dir)
        report.render_index(RUNS)

    on_codex = codex.handles(job.model)
    if on_codex:
        instructions = run_dir / report.DATA / "codex_instructions.md"
        instructions.write_text(job.system_prompt + "\n\n" + codex.READ_NOTE, encoding="utf-8")
        codex_tools = [t_sample, t_locate, t_check, t_submit, codex.read_tool(samples, sample_path)]

    try:
        async def consume(prompt: str, resume: str | None = None) -> None:
            nonlocal result
            if on_codex:
                result = await codex.run(prompt=prompt, instructions=instructions, tools=codex_tools,
                                         model=job.model, effort=job.effort, cwd=run_dir, events=events,
                                         log=log, verbose=job.verbose, resume=resume)
                results.append(result)
                return
            opts = dataclasses.replace(options, resume=resume) if resume else options
            async for msg in query(prompt=prompt, options=opts):
                events.record(msg)
                if isinstance(msg, AssistantMessage):
                    for b in msg.content:
                        if isinstance(b, ToolUseBlock) and not b.name.endswith(("sample", "locate", "check_copy_rate")):
                            log(f"  {b.name.replace('mcp__ghostdraft__', '')}", dim=True)
                        elif isinstance(b, TextBlock) and job.verbose:
                            log(b.text, dim=True)
                elif isinstance(msg, ResultMessage):
                    result = msg
                    results.append(msg)

        await consume(task)
        sid = getattr(result, "session_id", None)
        if job.min_copy is not None and st["final"] is None and sid:
            # With a copy floor a submission is required: one more message in the same session, never trimming by code.
            left = max(limit() - st["calls"], 0)
            nudge = (f"You ended without an accepted submission. This run requires one, with at least "
                     f"{job.min_copy:.0%} of the tokens from the base model. Submit now. Meet the floor by "
                     "replacing or cutting your own words; drop supporting details, or a point, if that is what "
                     "it takes: in this run the floor outranks completeness. "
                     + (f"You have {left} sample calls left." if left else
                        "The sample calls are used up, so a missing must-keep item no longer blocks submit.")
                     + " Do not end your turn without an accepted submit.")
            log("  no submission: asking once more for a submit at the floor", dim=True)
            events.add("nudge", text=nudge)
            st["nudged"] = True
            await consume(nudge, sid)
    except BaseException as e:
        stop = f"{type(e).__name__}: {e}"
        raise
    finally:
        events.close()
        try:
            finish()
        except Exception as e:  # noqa: BLE001 - a report bug must not hide the run's own outcome
            log(f"warning: could not write the run report: {e}")
    if warm_task.done() and not warm_task.cancelled() and warm_task.exception():
        log(f"warning: base model warm-up failed: {warm_task.exception()}")

    sp = st["final"]
    if sp is None:
        log(f"No submission. Agent stopped: {getattr(result, 'subtype', '?')} {getattr(result, 'errors', '')}\n"
            f"Trajectory: {run_dir / 'trajectory.md'}")
        sys.exit(1)

    print(render_ansi(sp, prompt_ids) if job.show else sp.text)
    save_out(job.out, sp.text)
    log(f"\n{sp.copy_rate:.0%} copied ({sp.tokens} tokens) · {st['calls']} sample calls · "
        f"{st['locate_calls']} locate calls · {getattr(result, 'num_turns', '?')} turns · "
        f"{round(time.time() - t0)}s\nreport: {run_dir / 'README.md'}")
    if account.is_code(lm.key):
        try:
            log(account.balance(account.fetch(lm.url, lm.key)))
        except account.AccountError:
            pass  # the piece is done: a failed look-up must not make it look like an error
    if job.show:
        log("legend: plain = base model · \x1b[36mcyan\x1b[0m = your task/docs · \x1b[33myellow\x1b[0m = Claude's own words")


# ---------------------------------------------------------------- setup / utilities

def warm(_args: argparse.Namespace) -> None:
    async def go():
        log("waking the base model (cold start takes a few minutes)...")
        log(f"ready in {await BaseLM().warm():.0f}s")
    asyncio.run(go())


def base(args: argparse.Namespace) -> None:
    async def go():
        lm = BaseLM()
        lm.top_p, lm.min_p = args.top_p, args.min_p
        for i, t in enumerate(await lm.complete(args.prompt, args.n, args.temperature, args.max_tokens)):
            print(f"\x1b[2m--- sample {i + 1} ---\x1b[0m\n{args.prompt}\x1b[1m{t}\x1b[0m\n")
    asyncio.run(go())


def runs(args: argparse.Namespace) -> None:
    """One line per saved run, oldest first, to compare variants side by side."""
    cols = [("run", 15), ("tags", 6), ("turns", 5), ("sec", 4), ("copy", 5), ("tok", 4),
            ("smp", 3), ("loc", 3), ("chk", 3), ("task", 0)]
    if not RUNS.is_dir():
        return log(f"no runs yet in {RUNS}")
    print("  ".join(f"{c:<{w}}" if w else c for c, w in cols))
    dirs = [d for d in sorted(RUNS.iterdir()) if d.is_dir() and report.load_meta(d)]
    for d in dirs[-args.last:]:
        m = report.load_meta(d)
        tf = next((p for p in (d / "task.md", d / "task.txt") if p.exists()), None)
        task = tf.read_text(encoding="utf-8").split("\n")[0] if tf else ""
        cells = [d.name, m.get("tags", "offset"), m.get("turns"), m.get("seconds"),
                 f"{m['copy_rate']:.0%}" if "copy_rate" in m else None, m.get("tokens"),
                 m.get("sample_calls"), m.get("locate_calls"), m.get("check_calls"), task[:50]]
        print("  ".join(f"{'-' if v is None else v!s:<{w}}" if w else str(v) for v, (_, w) in zip(cells, cols)))
    print("\nsmp/loc/chk = sample/locate/check_copy_rate calls ('-' = not recorded by that version)")
    print(f"details: {RUNS / 'README.md'}")


def report_cmd(args: argparse.Namespace) -> None:
    """Rebuild the markdown of saved runs; runs from before the reports existed are upgraded first."""
    if not RUNS.is_dir():
        return log(f"no runs yet in {RUNS}")
    dirs = [Path(p).resolve() for p in args.run] or sorted(d for d in RUNS.iterdir() if (d / "samples").is_dir())
    archive = HOME / "archive" / "legacy-run-files"
    for d in dirs:
        try:
            if any((d / f).exists() for f in report.LEGACY_FILES):
                notes = report.upgrade_legacy(d, archive)
                log(f"{d.name}: upgraded" + (f" ({'; '.join(notes)})" if notes else ""))
            else:
                report.import_transcript(d)
                report.render_run(d)
                log(f"{d.name}: rebuilt", dim=True)
        except Exception as e:  # noqa: BLE001 - one broken run must not stop the rest
            log(f"{d.name}: FAILED ({type(e).__name__}: {e})")
    report.render_index(RUNS)
    log(f"index: {RUNS / 'README.md'}")


def _share(v: str) -> float:
    x = float(v)
    if not 0 <= x <= 1:
        raise argparse.ArgumentTypeError("give a number from 0 to 1")
    return x


def _temperature(v: str) -> float:
    x = float(v)
    if not 0.1 <= x <= 2:
        raise argparse.ArgumentTypeError("give a number from 0.1 to 2")
    return x


def add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--top-p", type=_share, default=TOP_P,
                   help=f"draw from the likeliest words that add up to this probability (default {TOP_P}; 1 = all words)")
    p.add_argument("--min-p", type=_share, default=MIN_P,
                   help="drop words less likely than this share of the likeliest one, e.g. 0.02 "
                        "(default 0 = off; useful with --top-p 1)")


def add_loop_args(p: argparse.ArgumentParser) -> None:
    """Options of the construction loop, the same for every mode that runs it."""
    p.add_argument("--budget", type=int, default=BUDGET, help=f"max sample calls (default {BUDGET})")
    p.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--model", help=f"the planner (default {DEFAULT_MODEL}, or {codex.DEFAULT_MODEL} on codex)")
    p.add_argument("--backend", choices=["claude", "codex"],
                   help="what plans the piece: your Claude login, or your ChatGPT login through Codex "
                        "(default: codex when started from inside Codex, else claude)")
    p.add_argument("--tags", default=TAGS, choices=["offset", "quote"],
                   help="offset: <copy gen= c0= c1=/> found with `locate`; "
                        "quote: <copy gen=N>exact text</copy>, checked verbatim, no lookups")
    p.add_argument("-t", "--temperature", type=_temperature,
                   help="fix the base model's temperature for every draw, 0.1 to 2; below 1 it tends to repeat itself "
                        "(default: the planner chooses, usually about 1.05)")
    add_sampling_args(p)
    p.add_argument("--show", action="store_true", help="colour the output by source")
    p.add_argument("-v", "--verbose", action="store_true", help="print the planner's notes")


def main() -> None:
    ap = argparse.ArgumentParser(prog="ghostdraft", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("setup", "build_skill"):  # not part of every install
        if mod := optional(name):
            mod.add_parser(sub)
    sub.add_parser("warm", help="wake the GPU").set_defaults(fn=warm)
    account.add_parser(sub)

    b = sub.add_parser("base", help="raw base-model continuation")
    b.add_argument("prompt")
    b.add_argument("-n", type=int, default=2)
    b.add_argument("-t", "--temperature", type=_temperature, default=1.05)
    b.add_argument("-m", "--max-tokens", type=int, default=200)
    add_sampling_args(b)
    b.set_defaults(fn=base)

    # `write` is this command's name in V1 and still works
    c = sub.add_parser("construction", aliases=["write"], help="construct a new piece from a task")
    c.add_argument("task", nargs="?", help="the writing task (or use -f)")
    c.add_argument("-f", "--file", help="read the task from a file")
    c.add_argument("-o", "--out", help="also save the final text to this file (never overwrites)")
    c.add_argument("-c", "--context", nargs="*", help="documents the answer may quote from")
    c.add_argument("--brief", action="store_true",
                   help="the task holds detailed content notes: copying from it does not count toward the target")
    c.add_argument("--copy", type=float, default=COPY,
                   help=f"target share of tokens from base model/docs (default {COPY})")
    add_loop_args(c)
    c.set_defaults(fn=lambda a: asyncio.run(construction(a)))

    from .paraphrase import add_parser as add_paraphrase
    add_paraphrase(sub)

    if grade := optional("grade"):
        grade.add_parser(sub)

    r = sub.add_parser("runs", help="compare saved runs")
    r.add_argument("--last", type=int, default=20, help="show the most recent N runs (default 20)")
    r.set_defaults(fn=runs)

    rp = sub.add_parser("report", help="rebuild the markdown reports of saved runs")
    rp.add_argument("run", nargs="*", help="run folders (default: every run in runs/)")
    rp.set_defaults(fn=report_cmd)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
