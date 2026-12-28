"""The run: a planner draws passages from the base model, assembles them and hands the text in.

`construction` and `paraphrase` both run this loop; they differ only in the Job they give it. The planner has three tools:
`sample` draws, `check_copy_rate` assembles a draft, `submit` ends the run. Nothing in here judges the text or sends the
planner back to improve it, with one exception: a minimum that the user has set for the base model's share. What can go wrong
around the planner (a sleeping GPU, a dropped connection, a mistyped quote, a session that ends early) is handled here, without
telling it.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import math
import signal
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import account, base, codex, common, report
from .common import log
from .splice import RATE_VERSION, Spliced, own_stretches, own_words, render_ansi, save_sample, splice

# The settings of every run, whichever command starts it.
COPY = 0.90        # share of the wording that should be the base model's
BUDGET = 40        # draws. Only a stop against runaway runs
BUDGET_MINIMUM = 60  # likewise, for a run with a minimum share: more to choose from beats cutting a fact to reach it
SAMPLES = 8        # texts per draw, unless the planner asks for another number
MAX_TOKENS = 200   # length of a draw, likewise
EFFORT = "xhigh"
UNCOUNTED = frozenset({1})  # sample 1 is the task. An agent usually wrote it, so its wording is not a human's

NOT_SUBMITTED = "You ended without calling `submit`. Hand in the finished text now."
BELOW_MINIMUM = (" At least {}% of its wording has to be the base model's. If that can't be reached with everything in, "
                 "leave out the least important point.")
DRAFT_FILE = "not-submitted.md"


@dataclass
class Job:
    run_dir: Path
    task: str
    system_prompt: str
    model: str
    effort: str = EFFORT
    budget: int = BUDGET
    copy: float = COPY
    min_copy: float | None = None  # the user's own minimum: a text below it is not accepted
    context_files: list[tuple[int, str]] = field(default_factory=list)  # (sample id, name): documents to quote from
    temperature: float | None = None  # None: the planner chooses it for each draw
    top_p: float = base.TOP_P
    min_p: float = base.MIN_P
    repetition_penalty: float | None = None  # None: off, unless the planner asks for it in a draw
    frequency_penalty: float | None = None   # likewise
    verbose: bool = False
    show: bool = False
    out: Path | None = None  # also save the final text here
    meta: dict = field(default_factory=dict)  # extra fields for meta.json
    on_finish: Callable[[dict, Spliced | None], None] | None = None  # add to meta, write files


def _reply(text: str, failed: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], **({"is_error": True} if failed else {})}


def _number(value, cast, default, low, high):
    """A tool argument may arrive as a string, or out of range. Neither is worth a refusal."""
    try:
        return min(max(cast(value), low), high)
    except (TypeError, ValueError):
        return default


def draws(budget: int | None, min_copy: float | None) -> int:
    """The draws of a run: the user's number, else the default for a run with or without a minimum share."""
    return budget if budget is not None else BUDGET if min_copy is None else BUDGET_MINIMUM


class Desk:
    """The planner's tools, and everything they leave behind."""

    def __init__(self, job: Job) -> None:
        self.job, self.samples = job, job.run_dir / "samples"
        self.lm = base.BaseLM(uuid.uuid4().hex)
        self.lm.top_p, self.lm.min_p, self.lm.limit = job.top_p, job.min_p, job.budget
        self.next_id = 2 + len(job.context_files)
        self.first_drawn = self.next_id
        self.prompts: dict[int, str] = {}  # sample -> the prompt it continued
        self.calls = self.checks = 0
        self.failure: str | None = None  # why the last draw failed
        self.draft: str | None = None    # the last one the planner showed
        self.final: Spliced | None = None
        self.refusals = 0  # texts handed in below the user's minimum

    @property
    def drawn(self) -> int:
        return self.next_id - self.first_drawn

    @property
    def dead(self) -> bool:
        """The base model never answered. A text from such a run would be the planner's alone."""
        return self.failure is not None and self.drawn == 0

    def assemble(self, draft: str) -> Spliced:
        return splice(draft, self.samples, UNCOUNTED, self.prompts)

    async def sample(self, a: dict) -> dict:
        if self.lm.calls >= self.job.budget:
            return _reply(f"All {self.job.budget} draws of this run are used. Finish the text with what you have.", True)
        n = _number(a.get("n"), int, SAMPLES, 1, 8)
        length = _number(a.get("max_tokens"), int, MAX_TOKENS, 16, 700)
        heat = self.job.temperature
        if heat is None:
            heat = _number(a.get("temperature"), float, 1.05, 0.7, 1.5)
        repetition, frequency = self.job.repetition_penalty, self.job.frequency_penalty
        if repetition is None:
            repetition = _number(a.get("repetition_penalty"), float, base.REPETITION, 1.0, 1.3)
        if frequency is None:
            frequency = _number(a.get("frequency_penalty"), float, base.FREQUENCY, 0.0, 1.0)
        penalties = (f" repetition={repetition:g}" if repetition != base.REPETITION else "") \
            + (f" frequency={frequency:g}" if frequency != base.FREQUENCY else "")
        prompt = str(a.get("prompt") or "")
        log(f"  sample #{self.calls + 1}  n={n} T={heat} max={length}{penalties}  «{prompt[-70:].strip()}»", dim=True)
        try:
            texts = await self.lm.complete(prompt, n, heat, length, repetition, frequency)
        except base.PromptRefused as e:
            return _reply(f"This draw failed ({e}).", True)
        except Exception as e:  # noqa: BLE001 - anything that keeps the text from being drawn
            self.failure = str(e) or type(e).__name__
            log(f"  no draw: {self.failure}")
            return _reply("The base model cannot be reached, so this run is over. End your turn." if self.dead else
                          f"This draw failed ({self.failure}). The samples you have are still there.", True)
        self.calls += 1
        parts = []
        if penalties and self.lm.ignored:
            log("  this server doesn't know the penalties yet, so it draws without them")
            parts.append("(This server doesn't support the penalties: drawn without them.)")
        for text in texts:
            if text.strip():
                gen, self.next_id = self.next_id, self.next_id + 1
                self.prompts[gen] = prompt
                text = save_sample(self.samples, gen, text)
                parts.append(f"=== gen={gen} ({len(text)} chars) ===\n{text}")
        return _reply("\n\n".join(parts) or "(all samples came back empty)")

    async def check(self, a: dict) -> dict:
        self.checks += 1
        self.draft = str(a.get("draft") or "")
        sp = self.assemble(self.draft)
        log(f"  check: {sp.copy_rate:.0%} copied, {sp.tokens} tokens", dim=True)
        errors = "".join(f"ERROR: {e}\n" for e in sp.errors)
        yours = f"{self.yours(sp)}\n" if self.job.min_copy is not None else ""
        return _reply(f"copy rate: {sp.copy_rate:.1%} of {sp.tokens} tokens\n{errors}{yours}\n--- assembled text ---\n{sp.text}")

    @staticmethod
    def yours(sp: Spliced) -> str:
        """Which words count as the planner's. Told only the share, it looks for them by checking sentence after sentence."""
        return "counted as yours: " + (" | ".join(own_stretches(sp, UNCOUNTED)) or "nothing")

    def below_minimum(self, sp: Spliced) -> str | None:
        """What the planner is told about a text under the user's minimum: how far off it is, and which words are its own."""
        floor = self.job.min_copy
        if floor is None or sp.copy_rate >= floor:
            return None
        short = math.ceil(floor * sp.tokens - 1e-9) - round(sp.copy_rate * sp.tokens)
        return (f"Not submitted: {sp.copy_rate:.1%} of the wording is the base model's, and the user requires at least "
                f"{floor * 100:g}%. That is {short} of {sp.tokens} tokens short.\n{self.yours(sp)}")

    async def submit(self, a: dict) -> dict:
        self.draft = str(a.get("draft") or "") or self.draft
        sp = self.assemble(self.draft or "")
        if self.dead:
            return _reply("The base model never answered, so there is nothing to hand in. End your turn.", True)
        if not sp.text.strip():
            return _reply("There is no text yet: pass it as `draft`.", True)
        if sp.errors:  # only an offset tag can fail, and new runs are not taught those
            return _reply("Not submitted:\n" + "\n".join(sp.errors), True)
        if why := self.below_minimum(sp):
            self.refusals += 1
            log(f"  submit refused: {sp.copy_rate:.1%} borrowed, minimum {self.job.min_copy * 100:g}%", dim=True)
            return _reply(why, True)
        self.final = sp
        return _reply(f"Submitted ({sp.copy_rate:.1%} copied). You are done; end your turn now.")

    def tools(self) -> list:
        from claude_agent_sdk import tool
        draw = {
            "prompt": {"type": "string", "description": "The text to continue."},
            "n": {"type": "integer", "minimum": 1, "maximum": 8, "description": f"Samples to draw (default {SAMPLES})."},
            "max_tokens": {"type": "integer", "minimum": 16, "maximum": 700, "description": f"Default {MAX_TOKENS}."},
        }
        if self.job.temperature is None:  # otherwise the user has fixed it
            draw["temperature"] = {"type": "number", "minimum": 0.7, "maximum": 1.5,
                                   "description": "Default 1.05. Below 1.0 the output turns repetitive."}
        if self.job.repetition_penalty is None:
            draw["repetition_penalty"] = {
                "type": "number", "minimum": 1.0, "maximum": 1.3,
                "description": "Default 1, which is off. Above 1, whatever is already in the prompt or the draw becomes less "
                               "likely, names and figures from your notes included. 1.05 is mild; high values break sentences."}
        if self.job.frequency_penalty is None:
            draw["frequency_penalty"] = {
                "type": "number", "minimum": 0.0, "maximum": 1.0,
                "description": "Default 0, which is off. Above 0, a word becomes less likely each time the draw has used it. "
                               "The prompt doesn't count. 0.2 is mild."}
        draft = {"type": "string", "description": "The whole text, with its <copy> tags."}
        return [
            tool("sample", "Continue `prompt` with the base model. Returns each sample's id and text, without the prompt.",
                 {"type": "object", "properties": draw, "required": ["prompt"]})(self.sample),
            tool("check_copy_rate", "Assemble a draft: returns its text and the share of it that is the base model's.",
                 {"type": "object", "properties": {"draft": draft}, "required": ["draft"]})(self.check),
            tool("submit", "Hand in the finished text. Without a `draft`, the last checked one is handed in.",
                 {"type": "object", "properties": {"draft": draft}})(self.submit),
        ]


class ClaudePlanner:
    """The planner on a Claude login, closed off from the user's own settings, tools and files."""

    def __init__(self, job: Job, tools: list, events) -> None:
        from claude_agent_sdk import ClaudeAgentOptions, create_sdk_mcp_server
        self.job, self.events, self.results = job, events, []
        self.options = ClaudeAgentOptions(
            model=job.model,
            effort=job.effort,
            # adaptive is the model's default; "summarized" only makes the thinking text visible in the trajectory
            thinking={"type": "adaptive", "display": "summarized"},
            system_prompt=job.system_prompt,
            tools=["Read", "Grep", "Glob"],
            mcp_servers={"ghostdraft": create_sdk_mcp_server("ghostdraft", tools=tools)},
            strict_mcp_config=True,  # never load the user's own MCP servers
            setting_sources=[],      # no CLAUDE.md / user settings leak in
            skills=[],
            can_use_tool=self.guard,  # every tool call goes through it
            cwd=str(job.run_dir),
            max_turns=200,  # far above any run so far (93): the draws are what ends a run
        )

    async def guard(self, name: str, inp: dict, _ctx):
        from claude_agent_sdk import PermissionResultAllow, PermissionResultDeny
        if name.startswith("mcp__ghostdraft__"):
            return PermissionResultAllow()
        if name not in ("Read", "Grep", "Glob"):
            return PermissionResultDeny(message=f"{name} is not available here.")
        home = self.job.run_dir.resolve()
        if (home / (inp.get("file_path") or inp.get("path") or ".")).resolve().is_relative_to(home):
            return PermissionResultAllow()
        return PermissionResultDeny(message="Only files inside the working directory are readable.")

    async def turn(self, prompt: str, resume: str | None = None) -> None:
        from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, query
        async for msg in query(prompt=prompt, options=dataclasses.replace(self.options, resume=resume)):
            self.events.record(msg)
            if isinstance(msg, ResultMessage):
                self.results.append(msg)  # at once: an error may follow it
            elif isinstance(msg, AssistantMessage) and self.job.verbose:
                for b in msg.content:
                    if isinstance(b, TextBlock):
                        log(b.text, dim=True)


class CodexPlanner:
    """The planner on a ChatGPT login."""

    def __init__(self, job: Job, tools: list, events) -> None:
        self.job, self.events, self.results = job, events, []
        self.tools = [*tools, codex.read_tool(job.run_dir / "samples")]
        self.instructions = job.run_dir / report.DATA / "codex_instructions.md"
        self.instructions.write_text(job.system_prompt, encoding="utf-8")

    async def turn(self, prompt: str, resume: str | None = None) -> None:
        self.results.append(await codex.run(
            prompt=prompt, instructions=self.instructions, tools=self.tools, model=self.job.model, effort=self.job.effort,
            cwd=self.job.run_dir, events=self.events, log=log, verbose=self.job.verbose, resume=resume))


def _write_reports(job: Job, desk: Desk, results: list, started: float, stop: str | None) -> None:
    """meta.json, the raw transcript and the markdown reports, whether or not the run submitted."""
    sp, last = desk.final, results[-1] if results else None
    supplied = {1} | {gid for gid, _ in job.context_files}
    steps = report.build_steps(report.load_events(job.run_dir))[1]
    meta = {
        "run": job.run_dir.name, "started": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "submitted": sp is not None, "stop": stop or getattr(last, "subtype", None),
        "mode": "construction",
        "model": job.model, "effort": job.effort, "base_model": "TildeAI/TildeOpen-30b",
        "backend": "codex" if codex.handles(job.model) else "claude",
        "tags": "quote", "budget": job.budget,
        "context_files": [{"gen": g, "name": n} for g, n in job.context_files],
        "thinking_display": "summarized",
        "temperature": job.temperature, "top_p": job.top_p, "min_p": job.min_p,
        "repetition_penalty": job.repetition_penalty, "frequency_penalty": job.frequency_penalty,
        **({"penalties_ignored": True} if desk.lm.ignored else {}),
        "copy_target": max(job.copy, job.min_copy or 0), "copy_rate_version": RATE_VERSION,
        **({"min_copy": job.min_copy, "min_copy_met": None if sp is None else sp.copy_rate >= job.min_copy,
            "floor_refusals": desk.refusals} if job.min_copy is not None else {}),
        "copy_rate": None if sp is None else round(sp.copy_rate, 4), "tokens": None if sp is None else sp.tokens,
        "echoed_tokens": None if sp is None else sp.echoed,
        "own_words": None if sp is None else own_words(sp, UNCOUNTED),
        "chars_from_base_model": 0 if sp is None else sum(
            len(s.text) for s in sp.segments if s.source is not None and s.source not in supplied),
        "chars_total": None if sp is None else len(sp.text),
        "sample_calls": desk.calls, "samples_drawn": desk.drawn, "check_calls": desk.checks,
        # A resumed session reports turns per query but cost cumulatively for the session, so: sum against last.
        "steps": len(steps), "turns": sum(r.num_turns or 0 for r in results) if results else None,
        "api_equivalent_cost_usd": getattr(last, "total_cost_usd", None),
        "seconds": round(time.time() - started),
        "session_id": getattr(last, "session_id", None),
        **job.meta,
    }
    if job.on_finish:
        job.on_finish(meta, sp)
    (job.run_dir / report.DATA / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if report.save_transcript(job.run_dir, meta["session_id"]):
        report.patch_usage(job.run_dir)
    report.render_run(job.run_dir)
    report.render_index(common.RUNS)


@contextlib.contextmanager
def _stopped_by_sigterm():
    """Let a kill end the run like Ctrl-C does, so that the planner stops too and what exists is written down."""
    loop = asyncio.get_running_loop()
    try:
        loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    except (NotImplementedError, RuntimeError, ValueError):  # Windows, or not the main thread
        yield
        return
    try:
        yield
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


async def orchestrate(job: Job) -> str:
    """Run the planner. Prints, saves and returns the text; exits with the reason if there is none."""
    desk = Desk(job)
    warm = asyncio.create_task(desk.lm.warm())  # boot the GPU while the planner reads the task
    warm.add_done_callback(lambda t: t.cancelled() or t.exception())  # a real problem shows at the first draw
    (job.run_dir / "system_prompt.md").write_text(job.system_prompt, encoding="utf-8")
    log(f"ghostdraft {job.meta.get('mode', 'construction')} · {job.model} ({job.effort}) + TildeOpen-30B · "
        f"run {job.run_dir.name}")
    started, failure = time.time(), None
    events = report.EventLog(job.run_dir / report.DATA / "events.jsonl", started)
    events.add("prompt", text=job.task)
    planner = (CodexPlanner if codex.handles(job.model) else ClaudePlanner)(job, desk.tools(), events)
    try:
        with _stopped_by_sigterm():
            await planner.turn(job.task)
            session = planner.results[-1].session_id if planner.results else None
            if desk.final is None and not desk.dead and session:
                again = NOT_SUBMITTED if job.min_copy is None else NOT_SUBMITTED + BELOW_MINIMUM.format(f"{job.min_copy * 100:g}")
                events.add("nudge", text=again)
                await planner.turn(again, session)
    except BaseException as e:  # noqa: BLE001 - a text that was handed in is delivered first, whatever happened after
        failure = e
    warm.cancel()

    sp = desk.final
    if sp is not None:
        common.save_out(job.out, sp.text)
        try:
            print(render_ansi(sp, {1} | {gid for gid, _ in job.context_files}) if job.show else sp.text, flush=True)
        except (OSError, UnicodeError) as e:  # nobody is reading, or the terminal lacks a letter: final.md has it too
            log(f"warning: the text could not be printed ({type(e).__name__}). It is in {job.run_dir / 'final.md'}")
    elif desk.draft and (left := desk.assemble(desk.draft).text.strip()):
        (job.run_dir / DRAFT_FILE).write_text(left + "\n", encoding="utf-8")
    events.close()
    stop = desk.failure if desk.dead else f"{type(failure).__name__}: {failure}" if failure else None
    try:
        _write_reports(job, desk, planner.results, started, stop)
    except Exception as e:  # noqa: BLE001 - a report bug must not hide the run's own outcome
        log(f"warning: could not write the run report: {e}")
    if failure is not None and not isinstance(failure, Exception):
        raise failure  # stopped by the user
    if sp is None:
        draft = job.run_dir / DRAFT_FILE
        share = desk.assemble(desk.draft).copy_rate if desk.refusals else 1.0
        sys.exit((f"The base model never answered, so there is no text: {desk.failure}" if desk.dead else
                  f"The planner stopped: {failure}" if failure else
                  f"No text reached your minimum of {job.min_copy * 100:g}% base-model wording: the last draft has {share:.1%}."
                  if desk.refusals and share < job.min_copy else "No submission: the planner ended without a finished text.")
                 + (f"\nIts last draft, perhaps unfinished: {draft}" if draft.exists() else "")
                 + f"\nDetails: {job.run_dir / 'README.md'}")

    if failure is not None:
        log(f"note: the text was handed in, then the session ended with an error: {failure}")
    if not any(s.source is not None and s.source not in UNCOUNTED for s in sp.segments):
        log("WARNING: none of this text comes from the base model. The planner wrote all of it.")
    supplied = sum(len(s.text) for s in sp.segments if s.source in {gid for gid, _ in job.context_files})
    log(f"\n{sp.copy_rate:.0%} borrowed wording ({sp.tokens} tokens)"
        + (f", part of it from your documents ({supplied / len(sp.text):.0%})" if supplied else "")
        + (f" · your minimum: {job.min_copy * 100:g}%" if job.min_copy is not None else "")
        + f" · {desk.calls} sample calls · "
        f"{round(time.time() - started)}s\nreport: {job.run_dir / 'README.md'}")
    if account.is_code(desk.lm.key):
        with contextlib.suppress(account.AccountError):  # the piece is done: this must not look like an error
            log(account.balance(account.fetch(desk.lm.url, desk.lm.key)))
    if job.show:
        log("legend: plain = base model · \x1b[36mcyan\x1b[0m = your documents · \x1b[33myellow\x1b[0m = the planner's own words")
    return sp.text
