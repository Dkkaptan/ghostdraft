"""Markdown for the pages: escaping, colours by source, table cells and numbers."""

from __future__ import annotations

import difflib
import html
import re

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


def gen_list(ids: list[int]) -> str:
    """[2,3,4,7] -> '2–4, 7'."""
    if not ids:
        return "none"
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
