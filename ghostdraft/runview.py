"""A saved run as the pages see it: its steps and calls, its samples, where each part of the final text came from,
and the header each page starts with."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .runlog import load_events, load_meta
from .splice import Spliced, sample_path, splice, token_spans


@dataclass
class Call:
    id: str
    name: str
    input: dict
    t: float | None
    result: str | None = None
    is_error: bool = False
    t_result: float | None = None

    @property
    def wait(self) -> float | None:
        return self.t_result - self.t if self.t_result is not None and self.t is not None else None


@dataclass
class Step:
    n: int
    msg: str | None
    start: float | None  # time of the event before this step: the model was working from here
    end: float | None = None
    thinking: list[str] = field(default_factory=list)
    think_ms: int = 0
    texts: list[str] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)  # messages ghostdraft itself sent to Claude (e.g. a floor nudge)

    @property
    def model_time(self) -> float | None:
        return self.end - self.start if self.end is not None and self.start is not None else None


def build_steps(events: list[dict]) -> tuple[str, list[Step], dict | None]:
    prompt, steps, calls, result = "", [], {}, None
    prev_t, cur = 0.0, None
    for ev in events:
        typ, t = ev.get("type"), ev.get("t")
        if typ == "prompt":
            prompt = ev.get("text", "")
        elif typ == "nudge":
            steps.append(Step(len(steps) + 1, None, prev_t, end=t, notes=[ev.get("text", "")]))
            cur = None
        elif typ in ("thinking", "text", "tool_use"):
            if cur is None or cur.msg != ev.get("msg") or ev.get("msg") is None and cur.calls:
                cur = Step(len(steps) + 1, ev.get("msg"), prev_t)
                steps.append(cur)
            if ev.get("usage"):
                cur.usage = ev["usage"]
            if typ == "thinking":
                if ev.get("text"):
                    cur.thinking.append(ev["text"])
                cur.think_ms += ev.get("ms") or 0
            elif typ == "text":
                cur.texts.append(ev.get("text", ""))
            else:
                name = (ev.get("name") or "?").replace("mcp__ghostdraft__", "")
                call = Call(ev.get("id"), name, ev.get("input") or {}, t)
                cur.calls.append(call)
                calls[call.id] = call
            cur.end = t
        elif typ == "tool_result":
            call = calls.get(ev.get("id"))
            if call:
                call.result, call.is_error, call.t_result = ev.get("content", ""), bool(ev.get("is_error")), t
        elif typ == "result":
            result = ev
        if t is not None:
            prev_t = t
    return prompt, steps, result


_GEN_HDR = re.compile(r"^=== gen=(\d+) \((\d+) chars\) ===$", re.M)


@dataclass
class SampleCall:
    n: int
    step: Step
    call: Call
    gens: list[int]
    left: int | None


@dataclass
class Run:
    dir: Path
    meta: dict
    task: str
    steps: list[Step]
    result: dict | None
    sample_calls: list[SampleCall]
    gen_call: dict[int, SampleCall]
    prompt_of: dict[int, str]  # gen -> the prompt it continued (prompt-echo rule)
    input_ids: set[int]  # task (1) and context documents
    exclude: frozenset[int]
    final: Spliced | None
    draft: str | None
    used: dict[int, list[tuple[int, int]]]

    @property
    def name(self) -> str:
        return self.dir.name

    @property
    def current_rate(self) -> bool:
        """Whether its copy rate was saved under a numbered definition. Runs from before that are never measured again:
        every page prints the rate they saved."""
        return "copy_rate_version" in self.meta

    def sample_text(self, gen: int) -> str | None:
        p = sample_path(self.dir / "samples", gen)
        return p.read_text(encoding="utf-8") if p.exists() else None

    def splice(self, draft: str) -> Spliced:
        return splice(draft, self.dir / "samples", self.exclude, self.prompt_of)

    def source_label(self, src: int | None) -> str:
        if src is None:
            return "Claude (own words)"
        if src == 1:
            return "task (gen 1)"
        if src in self.input_ids:
            return f"context document (gen {src})"
        return f"base model (gen {src})"

    def pieces(self, sp: Spliced) -> list[tuple]:
        """Each segment coloured by source, with a tooltip naming it. Consecutive spans from different
        samples alternate between two blues so the seam between them is visible."""
        out, shade, last_gen = [], 0, None
        for s in sp.segments:
            if not s.text.strip():
                out.append((s.text, None))  # the spaces Claude puts between quotes are not worth colouring
            elif s.source is None:
                out.append((s.text, "claude", "Claude's own words"))
                last_gen = None
            elif s.source in self.input_ids:
                out.append((s.text, "input", f"{self.source_label(s.source)} · chars {s.start}–{s.start + len(s.text)}"))
                last_gen = None
            else:
                if last_gen is not None and s.source != last_gen:
                    shade ^= 1
                last_gen = s.source
                key = "base2" if shade else "base"
                tip = f"base model · gen {s.source} · chars {s.start}–{s.start + len(s.text)}"
                pos = 0
                for a, b in s.echo or []:
                    if a > pos:
                        out.append((s.text[pos:a], key, tip))
                    out.append((s.text[a:b], "claude", f"gen {s.source} repeating its prompt: counted as Claude's"))
                    pos = b
                if pos < len(s.text):
                    out.append((s.text[pos:], key, tip))
        return out

    def token_sources(self, sp: Spliced) -> dict:
        """o200k tokens per source; a token belongs to the source of most of its characters (as in the copy rate)."""
        owner: list = []
        for s in sp.segments:
            own = [s.source] * len(s.text)
            for a, b in s.echo or []:
                own[a:b] = [None] * (b - a)  # prompt echo counts as Claude's words
            owner += own
        counts: dict = {}
        for a, b in token_spans(sp.text):
            tally: dict = {}
            for src in owner[a:b]:
                tally[src] = tally.get(src, 0) + 1
            copied = {k: v for k, v in tally.items() if k is not None and k not in self.exclude}
            # same rule as the copy rate: copied when at least half its characters are copied
            pool = copied if sum(copied.values()) * 2 >= b - a else \
                {k: v for k, v in tally.items() if k not in copied}
            top = max(pool.items(), key=lambda kv: kv[1])[0]
            counts[top] = counts.get(top, 0) + 1
        return counts


def _fill_in_drafts(steps: list[Step]) -> None:
    """`submit` may come without a draft: the last one shown is then handed in. Put it into those calls."""
    shown = ""
    for c in (c for st in steps for c in st.calls if c.name in ("check_copy_rate", "submit")):
        if c.name == "submit" and not c.input.get("draft") and shown:
            c.input = {**c.input, "draft": shown}
        shown = str(c.input.get("draft") or "")


def load_run(run_dir: Path) -> Run:
    meta = load_meta(run_dir)
    events = load_events(run_dir)
    prompt, steps, result = build_steps(events)
    task_p = next((p for p in (run_dir / "task.md", run_dir / "task.txt") if p.exists()), None)
    task = task_p.read_text(encoding="utf-8") if task_p else prompt

    sample_calls, gen_call, prompt_of = [], {}, {}
    for st in steps:
        for c in st.calls:
            if c.name == "sample" and c.result is not None and not c.is_error:
                gens = [int(g) for g, _ in _GEN_HDR.findall(c.result)]
                ps = _prompt_list(c.input)
                # batched results are grouped under "--- prompt k ---"; a single-prompt call owns every gen
                blocks = re.split(r"^--- prompt (\d+) ---$", c.result, flags=re.M)
                if len(blocks) > 1:
                    for k, body in zip(blocks[1::2], blocks[2::2]):
                        for g, _ in _GEN_HDR.findall(body):
                            if int(k) <= len(ps):
                                prompt_of[int(g)] = ps[int(k) - 1]
                else:
                    prompt_of.update({g: ps[0] for g in gens})
                left = re.search(r"\[(\d+) sample calls left\]", c.result)
                sc = SampleCall(len(sample_calls) + 1, st, c, gens, int(left.group(1)) if left else None)
                sample_calls.append(sc)
                for g in gens:
                    gen_call[g] = sc

    if meta.get("context_files") is not None:
        input_ids = {1} | {c["gen"] for c in meta["context_files"]}
    else:  # older runs: everything before the first drawn sample was an input
        first = min(gen_call) if gen_call else 2
        input_ids = set(range(1, first))
    # since version 2 of the copy rate the task's wording never counts; before, only with --brief
    exclude = frozenset({1}) if meta.get("brief") or "copy_rate_version" in meta else frozenset()
    _fill_in_drafts(steps)

    draft = None
    for st in steps:
        for c in st.calls:
            if c.name == "submit" and c.result and c.result.startswith("Submitted"):
                draft = c.input.get("draft")
    final = splice(draft, run_dir / "samples", exclude, prompt_of) if draft is not None else None
    used: dict[int, list[tuple[int, int]]] = {}
    if final:
        for s in final.segments:
            if s.source is not None and s.text:
                used.setdefault(s.source, []).append((s.start, s.start + len(s.text)))
    return Run(run_dir, meta, task, steps, result, sample_calls, gen_call, prompt_of, input_ids, exclude, final,
               draft, used)


def _prompt_list(i: dict) -> list[str]:
    """A sample call's prompts: `prompts` (batched, ghostdraft paraphrase) or the single `prompt`."""
    ps = i.get("prompts")
    if isinstance(ps, str):
        ps = [ps]
    return [str(p) for p in ps] if ps else [i.get("prompt", "")]


def _sample_link(gen: int) -> str:
    return sample_path(Path("samples"), gen).as_posix()  # relative to the run folder


def _used_chars(spans: list[tuple[int, int]]) -> int:
    covered = set()
    for a, b in spans:
        covered.update(range(a, b))
    return len(covered)


def _nav(here: str, run: Run) -> str:
    links = [("README.md", "overview"), ("trajectory.md", "trajectory"), ("final.md", "final text (coloured)"),
             ("task.md", "task")]
    for name, label in (("system_prompt.md", "system prompt"), ("not-submitted.md", "last draft, not submitted")):
        if (run.dir / name).exists():
            links.append((name, label))
    parts = [f"**{label}**" if f == here else f"[{label}]({f})" for f, label in links]
    return "[← all runs](../README.md) · " + " · ".join(parts)


def _title(run: Run) -> str:
    first = next((ln.strip() for ln in run.task.splitlines() if ln.strip()), "untitled task")
    first = re.sub(r"^#+\s*", "", first)
    return first if len(first) <= 80 else first[:78].rstrip() + "…"
