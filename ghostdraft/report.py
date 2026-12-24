"""Markdown reports for a run: what the orchestrator did, step by step, and where every word came from.

A run folder looks like this:

    README.md         overview: settings, result, attributed final text, where time and tokens went
    trajectory.md     every step: thinking, notes, tool calls and their results, draft-to-draft changes
    samples.md        every base-model sample grouped by call, with the spans used in the final text marked
    final.md          the submitted text, nothing else (safe to copy)
    draft.md          the submitted draft with its <copy> tags
    task.md           the task as given
    system_prompt.md  the orchestrator's system prompt (runs from 12 Dec 2026 on)
    samples/          gen_NNNN.txt: the files the tools read; do not edit
    data/             meta.json, events.jsonl (the trajectory, one event per line), transcript.jsonl

Everything in the .md files is rebuilt from samples/ and data/, so the renderer can change and
`ghostdraft report` regenerates all runs. events.jsonl is written live by `ghostdraft construction`; runs made before
it existed are converted from the Claude Code session transcript (see `import_transcript`).
"""

from __future__ import annotations

import difflib
import html
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import optional
from .splice import Spliced, offset_form, sample_path, splice

DATA = "data"
PROJECTS = Path.home() / ".claude" / "projects"  # where Claude Code keeps session transcripts
LEGACY_FILES = ("task.txt", "final.txt", "draft_with_tags.txt", "draft_offsets.txt", "meta.json")


# ================================================================ events

def _usage(u: dict | None) -> dict | None:
    if not u:
        return None
    return {k: v for k, v in {
        "input": u.get("input_tokens"),
        "cache_read": u.get("cache_read_input_tokens"),
        "cache_write": u.get("cache_creation_input_tokens"),
        "output": u.get("output_tokens"),
        "thinking": (u.get("output_tokens_details") or {}).get("thinking_tokens"),
    }.items() if v is not None}


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


class EventLog:
    """Appends one JSON line per event to data/events.jsonl while the run happens."""

    def __init__(self, path: Path, t0: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.t0, self.f = t0, path.open("a", encoding="utf-8")

    def add(self, type_: str, **kw) -> None:
        self.f.write(json.dumps({"t": round(time.time() - self.t0, 3), "type": type_, **kw}, ensure_ascii=False) + "\n")
        self.f.flush()

    def record(self, msg) -> None:
        """Log one Claude Agent SDK message (duck-typed, so this module needs no SDK import)."""
        kind = type(msg).__name__
        if kind == "AssistantMessage":
            mid, usage = getattr(msg, "message_id", None), _usage(getattr(msg, "usage", None))
            for b in msg.content:
                bk = type(b).__name__
                if bk == "ThinkingBlock":
                    self.add("thinking", msg=mid, usage=usage, text=b.thinking)
                elif bk == "TextBlock":
                    self.add("text", msg=mid, usage=usage, text=b.text)
                elif bk == "ToolUseBlock":
                    self.add("tool_use", msg=mid, usage=usage, id=b.id, name=b.name, input=b.input)
        elif kind == "UserMessage" and isinstance(msg.content, list):
            for b in msg.content:
                if type(b).__name__ == "ToolResultBlock":
                    self.add("tool_result", id=b.tool_use_id, content=_text(b.content), is_error=bool(b.is_error))
        elif kind == "ResultMessage":
            self.add("result", subtype=msg.subtype, turns=msg.num_turns, cost_usd=msg.total_cost_usd,
                     session_id=msg.session_id, errors=getattr(msg, "errors", None),
                     terminal_reason=getattr(msg, "terminal_reason", None))

    def close(self) -> None:
        self.f.close()


def _ts(s: str | None) -> float | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() if s else None
    except ValueError:
        return None


def events_from_transcript(path: Path) -> list[dict]:
    """Convert a Claude Code session transcript (.jsonl) into the events.jsonl format.

    Thinking text is empty for runs made before thinking display was set to "summarized";
    its token count and duration survive.
    """
    out: list[dict] = []
    t0 = None
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("type") not in ("user", "assistant") or r.get("isSidechain"):
            continue
        ts = _ts(r.get("timestamp"))
        if t0 is None:
            t0 = ts
        t = round(ts - t0, 3) if ts is not None and t0 is not None else None
        m = r.get("message") or {}
        c = m.get("content")
        if r["type"] == "user":
            if isinstance(c, str):
                out.append({"t": t, "type": "prompt" if not out else "user", "text": c})
                continue
            for b in c or []:
                if b.get("type") == "tool_result":
                    out.append({"t": t, "type": "tool_result", "id": b.get("tool_use_id"),
                                "content": _text(b.get("content")), "is_error": bool(b.get("is_error"))})
            continue
        base = {"t": t, "msg": m.get("id") or r.get("requestId"), "usage": _usage(m.get("usage"))}
        for b in c or []:
            if b.get("type") == "thinking":
                out.append({**base, "type": "thinking", "text": b.get("thinking", ""), "ms": r.get("thinkingDurationMs")})
            elif b.get("type") == "text":
                out.append({**base, "type": "text", "text": b.get("text", "")})
            elif b.get("type") == "tool_use":
                out.append({**base, "type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": b.get("input")})
    return out


def find_transcript(run_dir: Path, session_id: str | None = None) -> Path | None:
    folder = PROJECTS / re.sub(r"[^A-Za-z0-9]", "-", str(run_dir.resolve()))
    if session_id and (folder / f"{session_id}.jsonl").exists():
        return folder / f"{session_id}.jsonl"
    found = sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def save_transcript(run_dir: Path, session_id: str | None = None) -> Path | None:
    """Copy the raw session transcript into data/ (Claude Code prunes its own copies after a while)."""
    src = find_transcript(run_dir, session_id)
    if src is None:
        return None
    dst = run_dir / DATA / "transcript.jsonl"
    dst.parent.mkdir(exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def patch_usage(run_dir: Path) -> None:
    """Replace the streamed (partial, mid-message) token counts in events.jsonl with the final ones
    from the saved transcript, matched by message id."""
    tr, ev = run_dir / DATA / "transcript.jsonl", run_dir / DATA / "events.jsonl"
    if not (tr.exists() and ev.exists()):
        return
    final = {e["msg"]: e["usage"] for e in events_from_transcript(tr) if e.get("msg") and e.get("usage")}
    events = load_events(run_dir)
    for e in events:
        if e.get("msg") in final:
            e["usage"] = final[e["msg"]]
    ev.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")


def import_transcript(run_dir: Path) -> bool:
    """For a run without events.jsonl: build it from the session transcript. True if it now exists."""
    ev = run_dir / DATA / "events.jsonl"
    if ev.exists():
        return True
    tr = run_dir / DATA / "transcript.jsonl"
    if not tr.exists() and save_transcript(run_dir) is None:
        return False
    events = events_from_transcript(tr)
    ev.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    return True


def load_events(run_dir: Path) -> list[dict]:
    p = run_dir / DATA / "events.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_meta(run_dir: Path) -> dict:
    for p in (run_dir / DATA / "meta.json", run_dir / "meta.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


# ================================================================ trajectory model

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

    @property
    def at(self) -> float | None:
        return self.end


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


# ================================================================ markdown helpers

_ESC = re.compile(r"([\\`*_\[\]<>|~#&])")


def esc(s: str) -> str:
    return _ESC.sub(r"\\\1", s)


def _line_start(s: str) -> str:
    """Stop the start of a line reading as a list, heading rule or code block."""
    n = len(s) - len(s.lstrip(" "))
    s = "&nbsp;" * n + s[n:]
    s = re.sub(r"^((?:&nbsp;)*)([-+=])", r"\1\\\2", s)
    return re.sub(r"^((?:&nbsp;)*)(\d+)([.)])", r"\1\2\\\3", s)


# Colours for VS Code's built-in preview (it allows inline styles). Translucent backgrounds keep the
# theme's text colour, so they read in light and dark themes. Blue/orange stays distinct for colour-blind
# readers, and Claude's spans also get an underline.
STYLES = {
    "base": "background:rgba(56,139,253,.16);border-radius:3px",
    "base2": "background:rgba(56,139,253,.36);border-radius:3px",  # alternates so adjacent samples stay distinct
    "claude": "background:rgba(255,140,0,.40);border-bottom:2px solid rgba(255,140,0,.95);border-radius:3px",
    "input": "background:rgba(46,160,67,.28);border-radius:3px",
    "del": "background:rgba(248,81,73,.25);text-decoration:line-through;border-radius:3px",
    "ins": "background:rgba(46,160,67,.32);border-radius:3px",
}


def chip(text: str, key: str) -> str:
    return f'<span style="{STYLES[key]}">{esc(text)}</span>'


LEGEND = (f"{chip('base model', 'base')} / {chip('next sample', 'base2')} · {chip('Claude', 'claude')} · "
          f"{chip('task or documents', 'input')}")


def _wrap(s: str, key: str | None, title: str | None) -> str:
    if not key:
        return s
    t = f' title="{html.escape(title, quote=True)}"' if title else ""
    return f'<span style="{STYLES[key]}"{t}>{s}</span>'


def prose(pieces: list[tuple], quote: bool = True) -> str:
    """Render text exactly as written (line breaks kept). Pieces are (text, style key or None[, tooltip])."""
    lines: list[list[tuple]] = [[]]
    for text, key, *rest in pieces:
        title = rest[0] if rest else None
        for i, part in enumerate(text.split("\n")):
            if i:
                lines.append([])
            if part:
                lines[-1].append((part, key, title))
    rendered = []
    for ln in lines:
        out = []
        for j, (part, key, title) in enumerate(ln):
            s = esc(part)
            if j == 0:
                s = _line_start(s)
            out.append(_wrap(s, key, title))
        rendered.append("".join(out))
    while rendered and not rendered[-1].strip():
        rendered.pop()
    block = []
    for i, s in enumerate(rendered):
        nxt = rendered[i + 1] if i + 1 < len(rendered) else ""
        block.append(s + ("\\" if s.strip() and nxt.strip() else ""))
    if quote:
        return "\n".join(f"> {s}" if s.strip() else ">" for s in block)
    return "\n".join(block)


def fence(s: str, lang: str = "text") -> str:
    f = "`" * max([3] + [len(m) + 1 for m in re.findall(r"`+", s)])
    return f"{f}{lang}\n{s.rstrip(chr(10))}\n{f}"


def details(summary: str, body: str, open_: bool = False) -> str:
    return f"<details{' open' if open_ else ''}><summary>{html.escape(summary)}</summary>\n\n{body}\n\n</details>"


def cell(s: str, limit: int | None = None) -> str:
    s = s.replace("\n", " ↵ ")
    if limit and len(s) > limit:
        s = s[:limit].rstrip() + "…"
    return esc(s)


def slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def dur(s: float | None) -> str:
    if s is None:
        return "–"
    if s < 10:
        return f"{s:.1f} s"
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{int(s // 60)} min {int(s % 60):02d} s"
    return f"{int(s // 3600)} h {int(s % 3600 // 60):02d} min"


def clock(s: float | None) -> str:
    return "–" if s is None else f"{int(s // 60)}:{int(s % 60):02d}"


def num(n) -> str:
    return "–" if n is None else f"{n:,}"


def pct(x) -> str:
    return "–" if x is None else f"{x:.1%}"


def gen_list(ids: list[int], link: str | None = None) -> str:
    """[2,3,4,7] -> '2–4, 7' (each id linked to its sample when `link` is given)."""
    if not ids:
        return "none"
    if link is not None:
        return ", ".join(f"[{g}]({link}#gen-{g})" for g in ids)
    runs, out = [], []
    for g in sorted(ids):
        if runs and g == runs[-1][1] + 1:
            runs[-1][1] = g
        else:
            runs.append([g, g])
    for a, b in runs:
        out.append(str(a) if a == b else f"{a}–{b}")
    return ", ".join(out)


def redline(a: str, b: str) -> tuple[list[tuple[str, str | None]], int, int]:
    """Word-level changes from a to b, and the number of words removed and added."""
    ta, tb = re.findall(r"\s+|\S+", a), re.findall(r"\s+|\S+", b)
    pieces, rm, add = [], 0, 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ta, tb, autojunk=False).get_opcodes():
        if op == "equal":
            pieces.append(("".join(ta[i1:i2]), None))
            continue
        if i1 < i2:
            pieces.append(("".join(ta[i1:i2]), "del"))
            rm += sum(1 for w in ta[i1:i2] if w.strip())
        if j1 < j2:
            pieces.append(("".join(tb[j1:j2]), "ins"))
            add += sum(1 for w in tb[j1:j2] if w.strip())
    return pieces, rm, add


# ================================================================ run analysis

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
        from .splice import _ENC
        owner: list = []
        for s in sp.segments:
            own = [s.source] * len(s.text)
            for a, b in s.echo or []:
                own[a:b] = [None] * (b - a)  # prompt echo counts as Claude's words
            owner += own
        toks = _ENC.encode(sp.text, disallowed_special=())
        _, starts = _ENC.decode_with_offsets(toks)
        ends = starts[1:] + [len(sp.text)]
        counts: dict = {}
        for a, b in zip(starts, ends):
            if b <= a:
                continue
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
    exclude = frozenset({1}) if meta.get("brief") else frozenset()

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


def _marked(text: str, spans: list[tuple[int, int]]) -> list[tuple[str, str | None]]:
    flags = bytearray(len(text))
    for a, b in spans:
        flags[a:b] = b"\x01" * (b - a)
    pieces, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and flags[j] == flags[i]:
            j += 1
        pieces.append((text[i:j], "base", f"used in the final text · chars {i}–{j}") if flags[i] else (text[i:j], None))
        i = j
    return pieces


def _used_chars(spans: list[tuple[int, int]]) -> int:
    covered = set()
    for a, b in spans:
        covered.update(range(a, b))
    return len(covered)


# ================================================================ renderers

def _nav(here: str, run: Run) -> str:
    links = [("README.md", "overview"), ("trajectory.md", "trajectory"), ("samples.md", "samples"),
             ("final.md", "final text (coloured)"), ("draft.md", "draft"), ("task.md", "task")]
    if (run.dir / "system_prompt.md").exists():
        links.append(("system_prompt.md", "system prompt"))
    parts = [f"**{label}**" if f == here else f"[{label}]({f})" for f, label in links]
    return "[← all runs](../README.md) · " + " · ".join(parts)


def _title(run: Run) -> str:
    first = next((ln.strip() for ln in run.task.splitlines() if ln.strip()), "untitled task")
    first = re.sub(r"^#+\s*", "", first)
    return first if len(first) <= 80 else first[:78].rstrip() + "…"


def _when(run: Run) -> str:
    try:
        return datetime.strptime(run.name[:15], "%Y%m%d-%H%M%S").strftime("%-d %b %Y, %H:%M")
    except ValueError:
        return run.name


def step_label(st: Step) -> str:
    """'Step 10 · locate ×8': the heading of a step (also its anchor in trajectory.md)."""
    groups: list[list] = []
    for c in st.calls:
        if groups and groups[-1][0] == c.name:
            groups[-1][1] += 1
        else:
            groups.append([c.name, 1])
    names = " + ".join(f"{n} ×{k}" if k > 1 else n for n, k in groups)
    return f"Step {st.n} · {names or ('ghostdraft message' if st.notes else 'message')}"


def _merge_locates(calls: list[Call]) -> list:
    """Consecutive locate calls in one step become one item (older runs sent one span per call)."""
    out: list = []
    for c in calls:
        if c.name == "locate" and out and isinstance(out[-1], list):
            out[-1].append(c)
        else:
            out.append([c] if c.name == "locate" else c)
    return out


def _locate_rows(c: Call) -> list[tuple[dict, str]]:
    i = c.input
    spans = i.get("spans") or ([{"gen": i.get("gen"), "text": i.get("text", "")}] if "gen" in i else [])
    res = {int(m.group(1)): m.group(2) for m in re.finditer(r"^(\d+)\. (.*)$", c.result or "", re.M)}
    rows = []
    for k, sp in enumerate(spans, 1):
        r = res.get(k) or ((c.result or "no result").strip() if len(spans) == 1 else "")
        rows.append((sp, "found" if r.startswith("<copy") else r))
    return rows


def _prompt_list(i: dict) -> list[str]:
    """A sample call's prompts: `prompts` (batched, ghostdraft paraphrase) or the single `prompt`."""
    ps = i.get("prompts")
    if isinstance(ps, str):
        ps = [ps]
    return [str(p) for p in ps] if ps else [i.get("prompt", "")]


def _temperature(run: Run, i: dict) -> float:
    """What a sample call was drawn at: the user's fixed value, else what the planner asked for."""
    fixed = run.meta.get("temperature")
    return fixed if fixed is not None else i.get("temperature", 1.05)


def _prompt_details(i: dict) -> str:
    ps = _prompt_list(i)
    if len(ps) == 1:
        tail = ps[0].rstrip()[-60:].replace("\n", " ")
        return details(f"Prompt · {len(ps[0]):,} chars · ends “…{tail}”", fence(ps[0]))
    return "\n\n".join(details(f"Prompt {k} of {len(ps)} · {len(p):,} chars · ends “…{p.rstrip()[-60:].replace(chr(10), ' ')}”",
                                 fence(p)) for k, p in enumerate(ps, 1))


def _call_summary(run: Run, c) -> tuple[str, str]:
    """(action, outcome) for the timeline table."""
    if isinstance(c, list):  # merged locate calls
        rows = [r for x in c for r in _locate_rows(x)]
        found = sum(1 for _, r in rows if r == "found" or r.startswith("<copy"))
        return f"locate{f' ×{len(c)}' if len(c) > 1 else ''} · {len(rows)} span{'s' * (len(rows) != 1)}", \
            f"{found}/{len(rows)} found"
    i = c.input
    if c.result is None:
        out = "no result (run ended)"
    elif c.is_error:
        out = "error: " + cell(c.result.splitlines()[0] if c.result else "", 60)
    else:
        out = ""
    if c.name == "sample":
        k = len(_prompt_list(i))
        act = (f"sample · {k} prompts × n={i.get('n', 3)}" if "prompts" in i else f"sample · n={i.get('n', 4)}") \
            + f" · T={_temperature(run, i)} · max {i.get('max_tokens', 200 if 'prompts' in i else 300)}"
        sc = next((s for s in run.sample_calls if s.call is c), None)
        if sc and not out:
            used = sum(1 for g in sc.gens if g in run.used)
            out = f"gen {gen_list(sc.gens)} · {used} used · waited {dur(c.wait)}"
    elif c.name == "check_copy_rate":
        act = "check_copy_rate"
        if not out:
            m = re.search(r"copy rate: ([\d.]+%) of (\d+) tokens", c.result)
            errs = len([e for e in c.result.split("ERRORS:", 1)[1].split("--- assembled text ---")[0].splitlines()
                        if e.strip()]) if "ERRORS:" in c.result else 0
            out = (f"**{m.group(1)}** of {m.group(2)} tok" if m else cell(c.result, 50)) + \
                  (f" · {errs} bad tag{'s' * (errs != 1)}" if errs > 0 else "")
    elif c.name == "locate":
        spans = i.get("spans") or ([i] if "gen" in i else [])
        act = f"locate · {len(spans)} span{'s' * (len(spans) != 1)}"
        if not out:
            miss = len(re.findall(r"^\d+\. (?:NOT FOUND|ERROR)", c.result, re.M))
            if "spans" in i:
                out = f"{len(spans) - miss}/{len(spans)} found"
            else:
                out = "found" if c.result.startswith("<copy") else cell(c.result, 50)
    elif c.name == "submit":
        act = "submit"
        if not out:
            out = ("**accepted** · " + c.result.split("(")[1].split(")")[0]) if c.result.startswith("Submitted") \
                else f"rejected · {c.result.count(chr(10))} bad tags"
    elif c.name in ("Read", "Grep", "Glob"):
        target = i.get("file_path") or i.get("pattern") or i.get("path") or ""
        act = f"{c.name} `{Path(target).name if c.name == 'Read' else cell(target, 40)}`"
        out = out or f"{num(len(c.result))} chars"
    else:
        act, out = c.name, out or cell(c.result or "", 50)
    return act, out


def _thinking_block(st: Step) -> str:
    tok = st.usage.get("thinking")
    head = "**Thinking**" + (f" · {num(tok)} tokens" if tok else "") + \
           (f" · {dur(st.think_ms / 1000)}" if st.think_ms else "")
    if st.thinking:
        body = "\n\n".join(st.thinking)
        return f"> {head}\n>\n" + "\n".join(f"> {ln}" if ln.strip() else ">" for ln in body.splitlines())
    if tok:
        return f"> {head} · *text not recorded*"
    return ""


def _render_locates(calls: list[Call]) -> str:
    rows = [r for c in calls for r in _locate_rows(c)]
    took = sum(c.wait or 0 for c in calls[-1:])
    head = f"**locate**{f' ×{len(calls)} (parallel calls)' if len(calls) > 1 else ''} · {len(rows)} " \
           f"span{'s' * (len(rows) != 1)}" + (f" · took {dur(took)}" if took >= 0.5 else "")
    table = ["| # | gen | passage | result |", "|---:|---:|---|---|"]
    table += [f"| {k} | {sp.get('gen')} | {cell(sp.get('text', ''), 70)} | {cell(r, 90)} |"
              for k, (sp, r) in enumerate(rows, 1)]
    return head + "\n\n" + "\n".join(table)


def _render_call(run: Run, c, prev_assembled: list) -> str:
    if isinstance(c, list):
        return _render_locates(c)
    out = []
    i = c.input
    wait = f" · took {dur(c.wait)}" if c.wait is not None and c.wait >= 0.5 else ""
    if c.name == "sample":
        sc = next((s for s in run.sample_calls if s.call is c), None)
        batch = "prompts" in i
        out.append(f"**sample** · " + (f"{len(_prompt_list(i))} prompts × " if batch else "")
                   + f"n={i.get('n', 3 if batch else 4)} · temperature {_temperature(run, i)} · "
                   f"max {i.get('max_tokens', 200 if batch else 300)} tokens{wait}"
                   + (f" · [call {sc.n}](samples.md#{slug(f'Call {sc.n}')})" if sc else ""))
        out.append(_prompt_details(i))
        if c.is_error or c.result is None:
            out.append(f"**Error:** {esc(c.result or 'no result')}")
        elif sc:
            rows = ["| gen | chars | used in final | opening |", "|---:|---:|---:|---|"]
            for g in sc.gens:
                txt = run.sample_text(g) or ""
                u = _used_chars(run.used.get(g, []))
                rows.append(f"| [{g}](samples.md#gen-{g}) | {len(txt):,} | {f'**{u:,}**' if u else '–'} | "
                            f"{cell(txt.strip(), 90)} |")
            out.append("\n".join(rows))
            if sc.left is not None:
                out.append(f"*{sc.left} sample calls left*")
    elif c.name in ("check_copy_rate", "submit"):
        draft = i.get("draft", "")
        if c.name == "submit":
            verdict = "accepted" if (c.result or "").startswith("Submitted") else "rejected"
            out.append(f"**submit** → **{verdict}**{wait}" +
                       (" · final text in [final.md](final.md)" if verdict == "accepted" else ""))
        else:
            m = re.search(r"copy rate: ([\d.]+%) of (\d+) tokens \(target ([\d.]+%)\)", c.result or "")
            out.append("**check_copy_rate** → " + (f"**{m.group(1)}** of {m.group(2)} tokens (target {m.group(3)})"
                                                    if m else esc(c.result or "no result")))
        errs = ""
        if c.result and "ERRORS:" in c.result:
            errs = c.result.split("ERRORS:", 1)[1].split("--- assembled text ---")[0].strip()
        elif c.result and c.result.startswith("Not submitted"):
            errs = c.result.split("\n", 1)[1] if "\n" in c.result else c.result
        if errs:
            out.append("Tags that did not resolve:\n\n" + "\n".join(f"- {esc(e)}" for e in errs.splitlines() if e.strip()))
        sp = run.splice(draft)
        out.append(details(f"Draft with tags · {len(draft):,} chars", fence(draft)))
        out.append(details(f"Assembled text · {sp.tokens} tokens · {sp.copy_rate:.1%} copied",
                           LEGEND + "\n\n" + prose(run.pieces(sp)),
                           open_=c.name == "check_copy_rate" and not prev_assembled))
        if prev_assembled:
            step_n, before = prev_assembled[-1]
            if before == sp.text:
                out.append(f"*Assembled text unchanged since step {step_n}.*")
            else:
                pieces, rm, add = redline(before, sp.text)
                out.append(details(f"Changes since step {step_n} · −{rm} / +{add} words",
                                   chip("removed", "del") + " · " + chip("added", "ins") + "\n\n" + prose(pieces),
                                   open_=True))
        prev_assembled.append((None, sp.text))  # step number filled in by the caller
    else:
        def rel(v):  # paths inside the run folder, shown relative to it (even if the folder has moved)
            if isinstance(v, str):
                m = re.search(rf"/{re.escape(run.name)}(?:/(.*))?$", v)
                if m:
                    return m.group(1) or "."
            return v
        args = ", ".join(f"{k}: `{rel(v)}`" for k, v in i.items() if isinstance(v, (str, int, float)))
        out.append(f"**{c.name}** {args}{wait}")
        if c.result is not None:
            out.append(details(f"Result · {len(c.result):,} chars", fence(c.result)))
    return "\n\n".join(out)


def render_trajectory(run: Run) -> str:
    L = [f"# Trajectory · {esc(_title(run))}", _nav("trajectory.md", run), ""]
    if not run.steps:
        L.append("*No trajectory was recorded for this run.*")
        return "\n".join(L) + "\n"
    calls = [c for st in run.steps for c in st.calls]
    total_out = sum(st.usage.get("output", 0) for st in run.steps)
    total_think = sum(st.usage.get("thinking", 0) or 0 for st in run.steps)
    L.append(f"{len(run.steps)} steps · {len(calls)} tool calls · {num(total_out)} output tokens "
             f"({num(total_think)} thinking) · ends at {clock(run.steps[-1].end)}")
    L.append("")
    L.append("Times are minutes:seconds from the moment the task was sent. *Model* is how long Claude worked "
             "before the step's last block (thinking + writing the call); *took* is how long the tool ran.")
    L += ["", "## Timeline", "", "| step | at | model | out tok (thinking) | action | outcome |",
          "|---:|---:|---:|---:|---|---|"]
    for st in run.steps:
        acts = [_call_summary(run, c) for c in _merge_locates(st.calls)] or \
            ([("ghostdraft → Claude", cell(" ".join(st.notes), 60))] if st.notes else
             [("message", cell(" ".join(st.texts), 60))])
        tok = f"{num(st.usage.get('output'))} ({num(st.usage.get('thinking'))})" if st.usage else "–"
        heading = step_label(st)
        L.append(f"| [{st.n}](#{slug(heading)}) | {clock(st.end)} | {dur(st.model_time)} | {tok} | "
                 + "<br>".join(a for a, _ in acts) + " | " + "<br>".join(o for _, o in acts) + " |")
    prev_assembled: list = []
    for st in run.steps:
        heading = step_label(st)
        L += ["", "---", "", f"## {heading}", "",
              f"at **{clock(st.end)}** · model {dur(st.model_time)}" +
              (f" · {num(st.usage.get('output'))} output tokens" if st.usage.get("output") else "") +
              (f" · cache read {num(st.usage.get('cache_read'))}" if st.usage.get("cache_read") else ""), ""]
        tb = _thinking_block(st)
        if tb:
            L += [tb, ""]
        for t in st.notes:
            L += ["**ghostdraft → Claude** (the run had no accepted submission): " + t.strip(), ""]
        for t in st.texts:
            L += ["**Claude:** " + t.strip(), ""]
        for c in _merge_locates(st.calls):
            L += [_render_call(run, c, prev_assembled), ""]
            if prev_assembled and prev_assembled[-1][0] is None:
                prev_assembled[-1] = (st.n, prev_assembled[-1][1])
    if run.result:
        r = run.result
        L += ["", "---", "", "## End of run", "",
              f"{r.get('subtype', '?')}" + (f" · {r['terminal_reason']}" if r.get("terminal_reason") else "")
              + (f" · {r['turns']} turns" if r.get("turns") else "")
              + (f" · ${r['cost_usd']:.2f} API-equivalent" if r.get("cost_usd") else "")]
        if r.get("errors"):
            L.append("\n".join(f"- {esc(str(e))}" for e in r["errors"]))
    return "\n".join(L) + "\n"


def render_samples(run: Run) -> str:
    L = [f"# Samples · {esc(_title(run))}", _nav("samples.md", run), ""]
    ids = sorted(int(p.stem[4:]) for p in (run.dir / "samples").glob("gen_*.txt") if p.stem[4:].isdigit())
    drawn = [g for g in ids if g not in run.input_ids]
    used = [g for g in drawn if g in run.used]
    L.append(f"{len(drawn)} samples from {len(run.sample_calls)} calls · {len(used)} used in the final text · "
             + chip("blue", "base") + " = spans that made it into the final text (hover for character offsets)")
    L += ["", "| call | step | at | n | T | max | gens | used |", "|---:|---:|---:|---:|---:|---:|---|---:|"]
    for sc in run.sample_calls:
        i = sc.call.input
        batch = "prompts" in i
        L.append(f"| [{sc.n}](#{slug(f'Call {sc.n}')}) | {sc.step.n} | {clock(sc.call.t)} | "
                 + (f"{len(_prompt_list(i))}×{i.get('n', 3)}" if batch else f"{i.get('n', 4)}") + " | "
                 f"{_temperature(run, i)} | {i.get('max_tokens', 200 if batch else 300)} | {gen_list(sc.gens)} | "
                 f"{sum(1 for g in sc.gens if g in run.used)} |")

    def sample_block(g: int) -> list[str]:
        txt = run.sample_text(g)
        if txt is None:
            return [f"### gen {g}", "", "*file missing*", ""]
        spans = run.used.get(g, [])
        u = _used_chars(spans)
        note = f"{len(txt):,} chars · " + (f"**{u:,} chars used** in {len(spans)} span{'s' * (len(spans) != 1)}"
                                           if u else "not used")
        return [f"### gen {g}", "", note, "", prose(_marked(txt, spans)) if txt.strip() else "> *(empty)*", ""]

    L += ["", "## Inputs", ""]
    for g in sorted(run.input_ids):
        txt = run.sample_text(g) or ""
        spans = run.used.get(g, [])
        label = "the task" if g == 1 else "context document"
        name = next((c["name"] for c in run.meta.get("context_files") or [] if c["gen"] == g), None)
        summary = f"gen {g} · {label}{f' ({name})' if name else ''} · {len(txt):,} chars · " + \
                  (f"{_used_chars(spans):,} chars used" if spans else "not used")
        L += [details(summary, prose(_marked(txt, spans))), ""]
    for sc in run.sample_calls:
        i = sc.call.input
        batch = "prompts" in i
        L += ["---", "", f"## Call {sc.n}", "",
              f"step [{sc.step.n}](trajectory.md#{slug(step_label(sc.step))})"
              f" · at {clock(sc.call.t)} · " + (f"{len(_prompt_list(i))} prompts × " if batch else "")
              + f"n={i.get('n', 3 if batch else 4)} · temperature {_temperature(run, i)} · "
              f"max {i.get('max_tokens', 200 if batch else 300)} tokens · waited {dur(sc.call.wait)}", "",
              _prompt_details(i), ""]
        for g in sc.gens:
            L += sample_block(g)
    orphans = [g for g in drawn if g not in run.gen_call]
    if orphans:
        L += ["---", "", "## Samples not matched to a call", ""]
        for g in orphans:
            L += sample_block(g)
    return "\n".join(L) + "\n"


def render_readme(run: Run) -> str:
    m, sp = run.meta, run.final
    L = [f"# {esc(_title(run))}", _nav("README.md", run), ""]
    status = "submitted" if sp else "**not submitted**"
    L.append(f"`{run.name}` · {_when(run)} · {m.get('model', '?')} ({m.get('effort', '?')}) steering "
             f"{m.get('base_model', 'base model').split('/')[-1]} · {status}")
    L.append("")
    steps = run.steps
    if sp:
        L.append(f"**{sp.copy_rate:.1%} copied** (target {m.get('copy_target', 0):.0%}) · {sp.tokens} tokens · "
                 f"{len(steps)} steps · {dur(m.get('seconds'))} · {m.get('sample_calls', len(run.sample_calls))} "
                 f"sample calls → {m.get('samples_drawn', '?')} samples"
                 + (f" · ${m['api_equivalent_cost_usd']:.2f} API-equivalent" if m.get("api_equivalent_cost_usd") else ""))
    elif m.get("stop"):
        L.append(f"Stopped: {esc(str(m['stop']))}")

    if sp:
        if grade := optional("grade"):
            L += grade.render_grade(run)

    L += ["", "## Settings", "", "| | |", "|---|---|"]
    ctx = m.get("context_files")
    rows = [("orchestrator", f"{m.get('model', '?')} · effort {m.get('effort', '?')}"),
            ("base model", m.get("base_model", "?")),
            ("copy tags", m.get("tags", "offset") + (" (`<copy gen=N>text</copy>`)" if m.get("tags") == "quote"
                                                     else " (`<copy gen= c0= c1=/>` found with `locate`)")),
            ("copy target", f"{m['copy_target']:.0%}" if m.get("copy_target") is not None else "–"),
            *([("copy floor (hard)", f"{m['min_copy']:.0%}: " + ("met" if m.get("min_copy_met") else
                                                               "not met (nothing submitted)" if m.get("min_copy_met") is False
                                                               else "no submission")
                + (f" · submit refused {m['floor_refusals']}× below it" if m.get("floor_refusals") else "")
                + f" · up to {m.get('extra_budget', 0)} extra sample calls while unmet")]
              if m.get("min_copy") is not None else []),
            ("brief", "yes: copying from the task does not count" if m.get("brief") else "no"),
            ("sample budget", str(m.get("budget", "–"))),
            *([("sampling", f"temperature {m.get('temperature') or 'chosen by the planner'}, "
                            f"top_p {m['top_p']}, min_p {m.get('min_p', 0)}")] if "top_p" in m else []),
            ("context documents", ", ".join(f"gen {c['gen']} = {c['name']}" for c in ctx) if ctx else
             ", ".join(f"gen {g}" for g in sorted(run.input_ids - {1})) or "none"),
            ("thinking text", m.get("thinking_display", "omitted (only token counts were kept)"))]
    if m.get("mode") == "paraphrase":
        if "request_words" in m:
            made = f"a request of {m['request_words']} words with {m['facts']} facts"
        else:  # up to V2 the source was taken apart into points
            made = (f"{m['core_points']} fixed points, {m.get('optional_points', 0)} optional, "
                    if "core_points" in m else f"{m.get('units', '?')} points, ") + f"{m.get('must_keep', '?')} must-keep items"
        rows = [("mode", "paraphrase: the orchestrator worked from a task made from the source ([task.md](task.md)) and "
                         "never saw the source ([data/source.md](data/source.md))"),
                ("paraphrase brief", f"{made}, made by "
                          f"{m.get('extract_model') or 'a saved brief'}, shuffled with seed {m.get('shuffle_seed')}"),
                *rows]
    L += [f"| {k} | {esc(str(v)) if '`' not in str(v) and '](' not in str(v) else v} |" for k, v in rows]

    if sp:
        own = sum(len(s.text) for s in sp.segments if s.source is None)
        inp = sum(len(s.text) for s in sp.segments if s.source in run.input_ids)
        base = len(sp.text) - own - inp
        toks = run.token_sources(sp)
        n_tok = max(sum(toks.values()), 1)
        L += ["", "## Where the words came from", "",
              LEGEND + (" (not counted as copied: `--brief`)" if 1 in run.exclude else "")
              + " · hover any span to see its source", "",
              prose(run.pieces(sp)), "",
              "| source | spans | chars | tokens | share of tokens |", "|---|---:|---:|---:|---:|"]
        agg: dict = {}
        for s in sp.segments:
            if s.text:
                a = agg.setdefault(s.source, [0, 0])
                a[0] += 1
                a[1] += len(s.text)
        total = max(len(sp.text), 1)
        for src, (k, ch) in sorted(agg.items(), key=lambda kv: -toks.get(kv[0], 0)):
            if src is None:
                label = chip("Claude (own words)", "claude")
            elif src in run.input_ids:
                label = chip(run.source_label(src), "input")
            else:
                label = f"{chip('base model', 'base')} [gen {src}](samples.md#gen-{src})"
            t = toks.get(src, 0)
            L.append(f"| {label} | {k} | {ch:,} | {t:,} | {t / n_tok:.0%} |")
        L.append(f"| **total** | {len(sp.segments)} | {len(sp.text):,} | {n_tok:,} | 100% |")
        own_t = toks.get(None, 0)
        inp_t = sum(v for k, v in toks.items() if k in run.input_ids)
        L += ["", f"By token: {chip('base model', 'base')} **{(n_tok - own_t - inp_t) / n_tok:.0%}** · "
                  f"{chip('Claude', 'claude')} **{own_t / n_tok:.0%}** · {chip('task and documents', 'input')} "
                  f"**{inp_t / n_tok:.0%}** of {n_tok:,} o200k tokens. By character: base model {base / total:.0%} · "
                  f"Claude {own / total:.0%} · inputs {inp / total:.0%}."]
        if o := m.get("own_words"):
            L += ["", f"The planner's longest unbroken stretch: {o['longest_run']} words"
                  + (f" («{esc(o['longest_run_text'])}»)" if o["longest_run"] else "")
                  + f". Its largest share of one paragraph: {o['worst_paragraph']:.0%}"
                  + (f" («{esc(o['worst_paragraph_text'])}…»)" if o["worst_paragraph"] else "") + "."]

    if sp and m.get("mode") == "paraphrase":
        L += ["", *render_paraphrase_checks(run, sp)]

    if steps:
        calls = [c for st in steps for c in st.calls]
        by = {}
        for c in calls:
            by.setdefault(c.name, []).append(c)
        model_t = sum(st.model_time or 0 for st in steps)
        L += ["", "## Where the time and tokens went", "",
              "| | calls | time | |", "|---|---:|---:|---|",
              f"| Claude thinking and writing | {len(steps)} steps | {dur(model_t)} | "
              f"{num(sum(st.usage.get('output', 0) for st in steps))} output tokens, "
              f"{num(sum(st.usage.get('thinking', 0) or 0 for st in steps))} of them thinking |"]
        for name, cs in sorted(by.items(), key=lambda kv: -sum(c.wait or 0 for c in kv[1])):
            extra = ""
            if name == "sample":
                extra = f"{sum(len(s.gens) for s in run.sample_calls)} samples"
            elif name == "locate":
                extra = f"{sum(len(c.input.get('spans') or [1]) for c in cs)} spans"
            L.append(f"| {name} | {len(cs)} | {dur(sum(c.wait or 0 for c in cs))} | {extra} |")
        L += ["", "Step by step: [trajectory.md](trajectory.md)."]
    return "\n".join(L) + "\n"


def paraphrase_checks(run: Run, sp: Spliced) -> dict | None:
    """Recomputed from data/source.md and data/brief.json, so `ghostdraft report` picks up metric changes."""
    src_p, brief_p = run.dir / DATA / "source.md", run.dir / DATA / "brief.json"
    if not src_p.exists():
        return run.meta.get("paraphrase")
    from .paraphrase import paraphrase_checks as compute
    keep = json.loads(brief_p.read_text(encoding="utf-8"))["brief"]["must_keep"] if brief_p.exists() else []
    return compute(sp.text, src_p.read_text(encoding="utf-8"), [str(k) for k in keep])


def render_paraphrase_checks(run: Run, sp: Spliced) -> list[str]:
    c = paraphrase_checks(run, sp)
    if not c:
        return []
    p = c["plan"]
    miss = c["must_keep_missing"]
    L = ["## Paraphrase checks", "",
         "How far the text kept the source's content and left its form. For reference, two early runs that "
         "followed their source sentence by sentence scored one-to-one 0.92 and 0.79, order 1.0, "
         "longest shared run 7 words.", "",
         "| check | value | |", "|---|---:|---|",
         f"| must-keep items missing | {len(miss)} | {esc(', '.join(miss)) if miss else 'all present'} |",
         f"| longest word run shared with the source | {c['longest_shared_run']} | "
         f"{esc(c['longest_shared_run_text']) if c['longest_shared_run'] >= 4 else ''} |",
         f"| source sentences rewritten one-to-one | {'–' if p['one_to_one'] is None else p['one_to_one']} | "
         f"{p['pairs']} of {p['source_sentences']} source sentences have a mutual best match (near 1 = sentence-by-sentence rewrite) |",
         f"| order kept (Kendall's tau of matched pairs) | {'–' if p['order'] is None else p['order']} | "
         "1 = source order, 0 = rebuilt |"]
    for k, r in enumerate(run.meta.get("reviews") or [], 1):
        found = "; ".join(f"{x['type']}: {x['note']}" for x in r["problems"]) or r.get("error") or "nothing wrong"
        L += [*(["", "Content checks at submit, against the source:", ""] if k == 1 else []), f"{k}. {esc(found)}"]
    if grade := optional("grade"):
        L += grade.render_scores(run)
    return L


def render_draft(run: Run) -> str:
    L = [f"# Draft · {esc(_title(run))}", _nav("draft.md", run), ""]
    if run.draft is None:
        L.append("*Nothing was submitted.*")
        return "\n".join(L) + "\n"
    L += ["The submitted draft, as Claude wrote it. Text outside tags is Claude's own.", "",
          fence(run.draft, "xml")]
    if run.final and run.meta.get("tags") == "quote":
        L += ["", "## Same draft as offset tags", "",
              "Comparable with offset-mode runs.", "", fence(offset_form(run.final), "xml")]
    return "\n".join(L) + "\n"


def render_final(run: Run) -> str:
    """The final text coloured by source, then the same text plain, for copying."""
    sp = run.final
    L = [f"# Final text · {esc(_title(run))}", _nav("final.md", run), ""]
    if sp is None:
        return "\n".join(L + ["*Nothing was submitted.*"]) + "\n"
    toks = run.token_sources(sp)
    n = max(sum(toks.values()), 1)
    own, inp = toks.get(None, 0), sum(v for k, v in toks.items() if k in run.input_ids)
    L += [f"**{sp.copy_rate:.1%} copied** · {n:,} tokens: {chip('base model', 'base')} {(n - own - inp) / n:.0%} · "
          f"{chip('Claude', 'claude')} {own / n:.0%} · {chip('task or documents', 'input')} {inp / n:.0%}", "",
          LEGEND + " · hover a span to see its source", "",
          prose(run.pieces(sp), quote=False), "", "---", "",
          details("Plain text, for copying", fence(sp.text))]
    return "\n".join(L) + "\n"


def render_run(run_dir: Path) -> Run:
    run = load_run(run_dir)
    (run_dir / "README.md").write_text(render_readme(run), encoding="utf-8")
    (run_dir / "trajectory.md").write_text(render_trajectory(run), encoding="utf-8")
    (run_dir / "samples.md").write_text(render_samples(run), encoding="utf-8")
    (run_dir / "draft.md").write_text(render_draft(run), encoding="utf-8")
    if run.final:
        (run_dir / "final.md").write_text(render_final(run), encoding="utf-8")
    if not (run_dir / "task.md").exists():
        (run_dir / "task.md").write_text(run.task, encoding="utf-8")
    return run


def render_index(runs_dir: Path) -> None:
    rows, grade = [], optional("grade")
    for d in sorted((p for p in runs_dir.iterdir() if p.is_dir() and load_meta(p)), reverse=True):
        m = load_meta(d)
        task_p = next((p for p in (d / "task.md", d / "task.txt") if p.exists()), None)
        first = next((ln.strip() for ln in (task_p.read_text(encoding="utf-8") if task_p else "").splitlines()
                      if ln.strip()), "")
        cost = m.get("total_cost_usd") or m.get("api_equivalent_cost_usd")
        copy = f"{m['copy_rate']:.0%}" if m.get("copy_rate") is not None else "—"
        score = f"{grade.index_cell(d)} | " if grade else ""
        rows.append(f"| [{d.name}]({d.name}/README.md) | {cell(first, 60)} | {score}"
                    f"{copy if m.get('submitted', True) else 'not submitted'} | {num(m.get('tokens'))} | "
                    f"{m.get('steps', m.get('turns', '–'))} | {dur(m.get('seconds'))} | "
                    f"{m.get('sample_calls', '–')} → {m.get('samples_drawn', '–')} | "
                    f"{m.get('locate_calls', '–')} | {m.get('check_calls', '–')} | {m.get('tags', 'offset')}"
                    f"{' · paraphrase' if m.get('mode') == 'paraphrase' else ''}"
                    " | "
                    f"{f'${cost:.2f}' if cost else '–'} |")
    L = ["# GHOSTDRAFT runs", "",
         f"{len(rows)} runs, newest first. Each run's overview links to its trajectory, samples and final text. "
         "Rebuilt after every `ghostdraft construction` or `ghostdraft paraphrase`; `ghostdraft report` rebuilds everything.", "",
         f"| run | task | {'grade | ' if grade else ''}copied | tokens | steps | time | sample calls → samples | locate | check | tags | cost |",
         f"|---|---|{'---:|' if grade else ''}---:|---:|---:|---:|---:|---:|---:|---|---:|", *rows, "",
         *([grade.INDEX_NOTE] if grade else []),
         "*cost* is the API-equivalent price the SDK reports (for paraphrase runs, brief extraction included); "
         "runs use the subscription login. "
         "*steps* are the orchestrator's model responses."]
    (runs_dir / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ================================================================ migration of runs made before these reports

def upgrade_legacy(run_dir: Path, archive: Path) -> list[str]:
    """Move a pre-report run to the new layout. Returns notes; legacy files are archived, never deleted.

    meta.json moves to data/. task.txt becomes task.md. final.txt, draft_with_tags.txt and
    draft_offsets.txt are archived only if the text rebuilt from the trajectory matches them exactly.
    """
    notes = []
    data = run_dir / DATA
    data.mkdir(exist_ok=True)
    if not import_transcript(run_dir):
        notes.append("no session transcript found: trajectory not rebuilt")
    old_meta = run_dir / "meta.json"
    if old_meta.exists() and not (data / "meta.json").exists():
        meta = json.loads(old_meta.read_text(encoding="utf-8"))
        events = load_events(run_dir)
        _, steps, _ = build_steps(events)
        src = find_transcript(run_dir)
        meta.setdefault("tags", "offset")
        meta.setdefault("brief", False)
        meta.update({"run": run_dir.name, "submitted": True, "steps": len(steps),
                     "session_id": src.stem if src else None})
        if "locate_calls" not in meta:
            loc = [c for st in steps for c in st.calls if c.name == "locate"]
            meta["locate_calls"] = len(loc)
            meta["located_spans"] = sum(len(c.input.get("spans") or [1]) for c in loc)
            meta["check_calls"] = sum(1 for st in steps for c in st.calls if c.name == "check_copy_rate")
        (data / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if (run_dir / "task.txt").exists() and not (run_dir / "task.md").exists():
        shutil.copy2(run_dir / "task.txt", run_dir / "task.md")

    run = render_run(run_dir)
    ok = run.final is not None and (run_dir / "final.txt").exists() and \
        (run_dir / "final.txt").read_text(encoding="utf-8") == run.final.text
    if (run_dir / "final.txt").exists() and not ok:
        notes.append("rebuilt final text differs from final.txt: legacy files kept in place")
        return notes
    dest = archive / run_dir.name
    for fn in LEGACY_FILES:
        if (run_dir / fn).exists():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(run_dir / fn), dest / fn)
    return notes
