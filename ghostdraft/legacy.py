"""Runs saved before these reports existed: the session transcript becomes events.jsonl, and the old files
move to the new layout. Only `ghostdraft report` comes here; report.py hands these names on."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from .runlog import DATA, _text, _usage, find_transcript, load_events, save_transcript
from .runview import build_steps

LEGACY_FILES = ("task.txt", "final.txt", "draft_with_tags.txt", "draft_offsets.txt", "meta.json")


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
    for line in path.read_text(encoding="utf-8").split("\n"):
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


def upgrade_legacy(run_dir: Path, archive: Path) -> list[str]:
    """Move a pre-report run to the new layout. Returns notes; legacy files are archived, never deleted.

    meta.json moves to data/. task.txt becomes task.md. final.txt, draft_with_tags.txt and
    draft_offsets.txt are archived only if the text rebuilt from the trajectory matches them exactly.
    """
    from .report import render_run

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
