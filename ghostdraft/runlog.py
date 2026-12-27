"""What a run writes while it happens: data/events.jsonl, the session transcript and meta.json. Read back here."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

DATA = "data"
PROJECTS = Path.home() / ".claude" / "projects"  # where Claude Code keeps session transcripts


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
    final: dict = {}
    for line in tr.read_text(encoding="utf-8").split("\n"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("type") == "assistant" and not r.get("isSidechain"):
            m = r.get("message") or {}
            if (mid := m.get("id") or r.get("requestId")) and (usage := _usage(m.get("usage"))):
                final[mid] = usage
    events = load_events(run_dir)
    for e in events:
        if e.get("msg") in final:
            e["usage"] = final[e["msg"]]
    ev.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")


def load_events(run_dir: Path) -> list[dict]:
    p = run_dir / DATA / "events.jsonl"
    if not p.exists():
        return []
    # split on "\n" only: splitlines() also breaks at U+2028, which JSON leaves unescaped inside a string
    return [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_meta(run_dir: Path) -> dict:
    for p in (run_dir / DATA / "meta.json", run_dir / "meta.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}
