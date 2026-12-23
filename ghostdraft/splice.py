"""Resolve <copy> tags and measure how much of a draft is borrowed.

Two tag forms, which may be mixed in one draft:
  <copy gen=7 c0=120 c1=286/>      offsets: characters 120..286 of samples/gen_0007.txt
  <copy gen=7>exact text</copy>    quote: the text must occur byte-for-byte in that sample

Matching is exact, with no whitespace or Unicode normalization of any kind: anything lenient would
let the orchestrator's own wording be counted as base-model text. The hints produced on a failed
match are diagnostics only; they never resolve a tag.

Prompt echo: the base model sometimes repeats wording from the prompt it was given (notes, a frame,
facts the orchestrator wrote). Given the prompt behind each sample, any stretch of a copied span that
repeats ECHO_RUN or more consecutive words of that prompt counts as the orchestrator's own words,
so a span cannot carry Claude's wording into the copy rate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import tiktoken

ECHO_RUN = 6  # a copied stretch repeating this many consecutive words of its sample's prompt is not counted
_WORD = re.compile(r"\w+(?:['’]\w+)*")

TAG = re.compile(
    r"<copy\s+gen=(?P<gen>\d+)\s+c0=(?P<c0>\d+)\s+c1=(?P<c1>\d+)\s*/>"
    # a quote may not contain another "<copy", so an unclosed tag cannot swallow the next one
    r"|<copy\s+gen=(?P<qgen>\d+)(?:\s+n=(?P<n>\d+))?\s*>(?P<quote>(?:(?!<copy\b).)*?)</copy>",
    re.S,
)
_ENC = tiktoken.get_encoding("o200k_base")  # Claude's tokenizer is not public


@dataclass
class Segment:
    text: str
    source: int | None  # sample id it was copied from, or None for the orchestrator's own words
    start: int | None = None  # offset of `text` in that sample
    echo: list[tuple[int, int]] | None = None  # ranges of `text` that repeat the sample's prompt


@dataclass
class Spliced:
    text: str
    segments: list[Segment]
    errors: list[str]
    copy_rate: float
    tokens: int
    echoed: int = 0  # tokens that would count as copied but repeat the prompt behind their sample


def sample_path(samples_dir: Path, gen: int) -> Path:
    return samples_dir / f"gen_{gen:04d}.txt"


class _Samples:
    """Reads each sample file once per splice/locate call."""

    def __init__(self, samples_dir: Path) -> None:
        self.dir, self.cache = samples_dir, {}

    def get(self, gen: int) -> str | None:
        if gen not in self.cache:
            p = sample_path(self.dir, gen)
            self.cache[gen] = p.read_text(encoding="utf-8") if p.exists() else None
        return self.cache[gen]

    def all_ids(self) -> list[int]:
        return sorted(int(p.stem[4:]) for p in self.dir.glob("gen_*.txt") if p.stem[4:].isdigit())


def _show(s: str, limit: int = 40) -> str:
    """Quote a snippet with line breaks and invisible spaces made visible."""
    if not s:
        return "(end of sample)"
    esc = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\u00a0": "\\u00a0", "\u202f": "\\u202f",
           "\u2009": "\\u2009", "\u200b": "\\u200b", "\ufeff": "\\ufeff"}
    body = "".join(esc.get(c, c) for c in s[:limit])
    return f"«{body}{'…' if len(s) > limit else ''}»"


def _mismatch_hint(samples: _Samples, gen: int, src: str, text: str) -> str:
    """Why `text` is not in sample `gen`: where it stops matching, or which samples do hold it."""
    lo, hi = 0, len(text)  # longest k with text[:k] in src (a monotone property: binary search)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if text[:mid] in src:
            lo = mid
        else:
            hi = mid - 1
    if lo >= min(12, len(text) // 2) and lo > 0:
        at = src.find(text[:lo])
        return (f"the first {lo} of {len(text)} chars match (at {at}), then the sample has "
                f"{_show(src[at + lo:at + lo + 20], 20)} where you wrote {_show(text[lo:lo + 20], 20)}")
    elsewhere = [g for g in samples.all_ids() if g != gen and text in (samples.get(g) or "")]
    if elsewhere:
        return "it occurs verbatim in " + ", ".join(f"gen={g}" for g in elsewhere[:3]) + " (wrong sample id?)"
    return f"its opening does not occur in gen={gen}"


def _occurrences(src: str, text: str, limit: int) -> list[int]:
    hits, j = [], src.find(text)
    while j != -1 and len(hits) < limit:
        hits.append(j)
        j = src.find(text, j + 1)
    return hits


def echo_ranges(text: str, prompt: str, n: int = ECHO_RUN) -> list[tuple[int, int]]:
    """Character ranges of `text` covered by runs of `n`+ consecutive words that also occur in `prompt`
    (case-insensitive, curly and straight apostrophes alike). Merged and sorted."""
    def toks(s: str) -> list[re.Match]:
        return list(_WORD.finditer(s))

    def key(m: re.Match) -> str:
        return m.group(0).lower().replace("’", "'")

    pw = [key(m) for m in toks(prompt)]
    grams = {tuple(pw[i:i + n]) for i in range(len(pw) - n + 1)}
    tw = toks(text)
    out: list[tuple[int, int]] = []
    for i in range(len(tw) - n + 1):
        if tuple(key(m) for m in tw[i:i + n]) in grams:
            a, b = tw[i].start(), tw[i + n - 1].end()
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], b))
            else:
                out.append((a, b))
    return out


def splice(draft: str, samples_dir: Path, exclude: frozenset[int] = frozenset(),
           prompts: dict[int, str] | None = None) -> Spliced:
    """`exclude`: sample ids whose spans resolve normally but do not count as copied (e.g. a --brief task).
    `prompts`: the prompt behind each drawn sample; stretches that repeat it are not counted (see top)."""
    samples = _Samples(samples_dir)
    segments: list[Segment] = []
    errors: list[str] = []

    def literal(text: str) -> None:
        segments.append(Segment(text, None))
        i = min((k for k in (text.find("<copy"), text.find("</copy")) if k != -1), default=-1)
        if i != -1:
            errors.append(f"malformed or unclosed tag near {_show(text[i:], 50)}: it was kept as literal text")

    pos = 0
    for m in TAG.finditer(draft):
        if m.start() > pos:
            literal(draft[pos:m.start()])
        pos = m.end()
        if m["gen"] is not None:
            gen, c0, c1 = int(m["gen"]), int(m["c0"]), int(m["c1"])
            label, src = m.group(0), samples.get(gen)
            if src is None:
                problem = f"no sample gen_{gen:04d}.txt"
            elif not (0 <= c0 < c1 <= len(src)):
                problem = f"offsets outside 0..{len(src)}"
            else:
                segments.append(Segment(src[c0:c1], gen, c0))
                continue
        else:
            gen, quote, n = int(m["qgen"]), m["quote"], int(m["n"] or 1)
            label, src = f"<copy gen={gen}>{_show(quote)}</copy>", samples.get(gen)
            hits = _occurrences(src, quote, n) if src is not None and quote else []
            if src is None:
                problem = f"no sample gen_{gen:04d}.txt"
            elif not quote:
                problem = "empty quote"
            elif not hits:
                problem = "not verbatim in the sample: " + _mismatch_hint(samples, gen, src, quote)
            elif len(hits) < n:
                problem = f"n={n} asked for, but the text occurs {len(hits)} time(s)"
            else:
                c0 = hits[n - 1]
                segments.append(Segment(src[c0:c0 + len(quote)], gen, c0))
                continue
        errors.append(f"{label}: {problem}")
        segments.append(Segment(m.group(0), None))
    if pos < len(draft):
        literal(draft[pos:])

    if prompts:
        for s in segments:
            if s.source is not None and s.source in prompts:
                s.echo = echo_ranges(s.text, prompts[s.source]) or None
    text = "".join(s.text for s in segments)
    rate, n, echoed = _copy_rate(segments, text, exclude)
    return Spliced(text, segments, errors, rate, n, echoed)


def offset_form(sp: Spliced) -> str:
    """The same draft with every resolved tag written as an offset tag."""
    return "".join(s.text if s.source is None else f"<copy gen={s.source} c0={s.start} c1={s.start + len(s.text)}/>"
                   for s in sp.segments)


def locate_spans(samples_dir: Path, spans: list[dict], max_hits: int = 5) -> tuple[str, int]:
    """Look up many passages at once. One numbered line per span; a miss never hides the other results.

    Returns the report and the number of spans found.
    """
    samples = _Samples(samples_dir)
    lines, found = [], 0
    for i, sp in enumerate(spans, 1):
        gen, t = sp.get("gen"), sp.get("text") or ""
        try:
            gen = int(gen)
        except (TypeError, ValueError):
            pass
        src = samples.get(gen) if isinstance(gen, int) else None
        if src is None:
            lines.append(f"{i}. ERROR: no sample gen={gen}")
        elif not t:
            lines.append(f"{i}. ERROR: empty text")
        elif not (hits := _occurrences(src, t, max_hits)):
            lines.append(f"{i}. NOT FOUND in gen={gen}: {_show(t)}: {_mismatch_hint(samples, gen, src, t)}")
        else:
            found += 1
            tags = "  ".join(f"<copy gen={gen} c0={h} c1={h + len(t)}/>" for h in hits)
            more = f"  ({len(hits)} occurrences: pick one)" if len(hits) > 1 else ""
            lines.append(f"{i}. {tags}{more}  {_show(t, 24)}")
    if found < len(spans):
        lines.append(f"\n{len(spans) - found} of {len(spans)} not resolved. Fix only those and locate them again "
                     "in one call; the tags above are valid as they are.")
    return "\n".join(lines), found


def copied_mask(segments: list[Segment], exclude: frozenset[int] = frozenset()) -> tuple[bytearray, bytearray]:
    """Per character of the spliced text: 1 where it counts as copied; and 1 where it was copied but echoes a prompt."""
    n = sum(len(s.text) for s in segments)
    copied, echo = bytearray(n), bytearray(n)
    i = 0
    for s in segments:
        if s.source is not None and s.source not in exclude:
            copied[i:i + len(s.text)] = b"\x01" * len(s.text)
            for a, b in s.echo or []:
                copied[i + a:i + b] = bytes(b - a)
                echo[i + a:i + b] = b"\x01" * (b - a)
        i += len(s.text)
    return copied, echo


def _copy_rate(segments: list[Segment], text: str,
               exclude: frozenset[int] = frozenset()) -> tuple[float, int, int]:
    """Fraction of tokens whose characters come mostly from copied spans; also the tokens lost to prompt echo."""
    if not text:
        return 0.0, 0, 0
    copied, echo = copied_mask(segments, exclude)
    tokens = _ENC.encode(text, disallowed_special=())
    _, starts = _ENC.decode_with_offsets(tokens)
    ends = starts[1:] + [len(text)]
    hit = echoed = 0
    for a, b in zip(starts, ends):
        if b <= a:
            continue
        if sum(copied[a:b]) * 2 >= (b - a):
            hit += 1
        elif sum(echo[a:b]) * 2 >= (b - a):
            echoed += 1
    return hit / len(tokens), len(tokens), echoed


def broken_words(sp: Spliced, samples_dir: Path) -> list[str]:
    """Borrowed spans that start or end inside a word of their sample and leave a fragment in the text
    ("Sti So I read"). A cut that the neighbouring text completes ("walk" + "ing") is fine."""
    samples, out, off = _Samples(samples_dir), [], 0
    for s in sp.segments:
        a, b = off, off + len(s.text)
        off = b
        if s.source is None or not s.text:
            continue
        src, end = samples.get(s.source) or "", s.start + len(s.text)
        if s.start and src[s.start - 1].isalnum() and s.text[0].isalnum() and not (a and sp.text[a - 1].isalnum()):
            out.append(f"the span from gen={s.source} starts inside a word: {_show(s.text, 20)}")
        if src[end:end + 1].isalnum() and s.text[-1].isalnum() and not sp.text[b:b + 1].isalnum():
            out.append(f"the span from gen={s.source} ends inside a word: {_show(s.text[-20:], 20)}")
    return out


def own_words(sp: Spliced, exclude: frozenset[int] = frozenset()) -> dict:
    """Where the planner's own words sit, which the overall copy rate hides: its longest unbroken stretch,
    and its share of the words in the paragraph where that share is highest."""
    copied, _ = copied_mask(sp.segments, exclude)
    longest, start, run, worst, worst_text = (0, ""), 0, 0, 0.0, ""
    for para in re.finditer(r"[^\n]+", sp.text):
        run = own = n = 0  # a stretch ends with its paragraph
        for w in _WORD.finditer(sp.text, para.start(), para.end()):
            n += 1
            if sum(copied[w.start():w.end()]) * 2 >= w.end() - w.start():
                run = 0
                continue
            own += 1
            start = w.start() if run == 0 else start
            run += 1
            if run > longest[0]:
                longest = (run, sp.text[start:w.end()])
        if n >= 20 and own / n > worst:  # headings and one-liners say nothing about the prose
            worst, worst_text = own / n, para.group(0)
    return {"longest_run": longest[0], "longest_run_text": longest[1],
            "worst_paragraph": round(worst, 2), "worst_paragraph_text": worst_text[:60]}


def render_ansi(sp: Spliced, prompt_ids: set[int]) -> str:
    """Terminal view: base-model text plain, user-supplied text cyan, Claude's own words yellow."""
    out = []
    for s in sp.segments:
        if s.source is None:
            out.append(f"\x1b[33m{s.text}\x1b[0m")
        elif s.source in prompt_ids:
            out.append(f"\x1b[36m{s.text}\x1b[0m")
        else:
            out.append(s.text)
    return "".join(out)
