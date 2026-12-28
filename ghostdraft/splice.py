"""Resolve <copy> tags and measure how much of a draft is borrowed.

New runs use one tag, and it cannot fail:
  <copy gen=7>borrowed text</copy>
The text stays exactly as the planner typed it. What is credited to the base model is only what is byte for byte in that
sample: the whole quote if it is exact, otherwise every run of MIN_RUN or more words that is. The rest is the planner's. So
changing a word inside a borrowed passage needs no second tag, and wrapping one's own sentence in a tag earns nothing.

Drafts of older runs may also hold offset tags, <copy gen=7 c0=120 c1=286/>: characters 120..286 of samples/gen_0007.txt.

Prompt echo: the base model sometimes repeats wording from the prompt it was given (notes, a frame, facts the planner
wrote). Any stretch of a sample that repeats ECHO_RUN or more consecutive words of its prompt counts as the planner's,
however the tags cut it up.
"""

from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from .textsim import WORD, shared_grams

RATE_VERSION = 2  # of the copy rate's definition, saved with each run: rates of different versions don't compare
ECHO_RUN = 6
MIN_RUN = 4

TAG = re.compile(
    r"""<copy(?P<attrs>(?:\s+[a-z]\w*\s*=\s*(?:\d+|"\d+"|'\d+'))+)\s*"""
    # a quote may not contain another "<copy", so an unclosed tag cannot swallow the next one
    r"(?:/>|>(?P<quote>(?:(?!<copy\b).)*?)</copy>)",
    re.S,
)
_ATTR = re.compile(r"""(\w+)\s*=\s*["']?(\d+)""")
_STRAY = re.compile(r"<copy(?![\w-])[^<>]*>|</copy\s*>")  # half a tag: the markup goes, the words stay
_PIECE = re.compile(r"\w+|\s+|[^\w\s]")
_ALIKE = str.maketrans({**dict.fromkeys("’‘", "'"), **dict.fromkeys("“”„«»", '"'), **dict.fromkeys("–—", "-")})


@cache
def encoding():
    """The o200k_base tokenizer (Claude's is not public). Its first use on a computer downloads 3.6 MB. tiktoken would keep
    that in the temporary folder, which the system empties, so it goes next to the runs instead."""
    import tiktoken
    home = Path(os.environ.get("GHOSTDRAFT_HOME") or "~/.ghostdraft").expanduser()
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(home / "cache"))
    return tiktoken.get_encoding("o200k_base")


def token_spans(text: str) -> list[tuple[int, int]]:
    """The characters each token covers. A character made of several tokens (an emoji) belongs to all of them."""
    enc = encoding()
    starts = enc.decode_with_offsets(enc.encode(text, disallowed_special=()))[1]
    return [(a, max(b, a + 1)) for a, b in zip(starts, starts[1:] + [len(text)])]


@dataclass
class Segment:
    text: str
    source: int | None  # sample id it was copied from, or None for the planner's own words
    start: int | None = None  # offset of `text` in that sample
    echo: list[tuple[int, int]] | None = None  # ranges of `text` that repeat the sample's prompt


@dataclass
class Spliced:
    text: str
    segments: list[Segment]
    errors: list[str]  # offset tags that point nowhere; quote tags have none
    copy_rate: float
    tokens: int
    echoed: int = 0  # tokens that would count as copied but repeat the prompt behind their sample


def sample_path(samples_dir: Path, gen: int) -> Path:
    return samples_dir / f"gen_{gen:04d}.txt"


def save_sample(samples_dir: Path, gen: int, text: str) -> str:
    """Save a text and return it as it will be read back: Python turns every line ending into \\n on reading, so the
    planner must be shown that form too."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    sample_path(samples_dir, gen).write_text(text, encoding="utf-8")
    return text


class _Samples(dict):
    """The sample files by id, each read once. A missing one is ""."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def __missing__(self, gen: int) -> str:
        p = sample_path(self.folder, gen)
        self[gen] = p.read_text(encoding="utf-8") if p.is_file() else ""
        return self[gen]

    def ids(self) -> list[int]:
        return sorted(int(p.stem[4:]) for p in self.folder.glob("gen_*.txt") if p.stem[4:].isdigit())


def _nth(src: str, text: str, n: int) -> int:
    """Where `text` occurs for the n-th time in `src`, or for the last time if there are fewer. -1 if nowhere."""
    at = src.find(text)
    while n > 1 and at != -1 and (later := src.find(text, at + 1)) != -1:
        at, n = later, n - 1
    return at


def _matched(quote: str, gen: int, src: str) -> list[Segment]:
    """`quote` cut into segments, crediting the runs of MIN_RUN+ words that `src` has too. Quote marks, dashes and spaces of
    another style don't end a run, but only what is byte for byte the same is credited."""
    a, b = list(_PIECE.finditer(src)), list(_PIECE.finditer(quote))

    def keys(pieces: list[re.Match]) -> list[str]:
        return [" " if p.group().isspace() else p.group().translate(_ALIKE) for p in pieces]

    out: list[Segment] = []

    def add(text: str, start: int | None) -> None:
        last = out[-1] if out else None
        if last and (last.source is None) == (start is None) and (start is None or last.start + len(last.text) == start):
            last.text += text
        elif text:
            out.append(Segment(text, None if start is None else gen, start))

    done = 0
    for m in difflib.SequenceMatcher(None, keys(a), keys(b), autojunk=False).get_matching_blocks():
        run = b[m.b:m.b + m.size]
        if sum(p.group()[0].isalnum() for p in run) < MIN_RUN:
            continue
        add(quote[done:run[0].start()], None)
        for theirs, ours in zip(a[m.a:m.a + m.size], run):
            add(ours.group(), theirs.start() if theirs.group() == ours.group() else None)
        done = run[-1].end()
    add(quote[done:], None)
    return out


def _resolve(samples: _Samples, gen: int, quote: str, n: int, exclude: frozenset[int]) -> list[Segment]:
    """The segments of one quote tag. Their texts always join to `quote`."""
    if (at := _nth(samples[gen], quote, n)) != -1:
        return [Segment(quote, gen, at)]
    words = WORD.findall(quote)
    if len(words) < MIN_RUN:
        return [Segment(quote, None)]
    ids = [g for g in samples.ids() if g not in exclude]
    for g in ids:  # the right words under the wrong number
        if (at := samples[g].find(quote)) != -1:
            return [Segment(quote, g, at)]
    found = _matched(quote, gen, samples[gen])
    if all(s.source is None for s in found):
        def shared(g: int) -> int:
            return len(shared_grams(words, WORD.findall(samples[g]), MIN_RUN))
        best = max(ids, key=shared, default=gen)
        found = _matched(quote, best, samples[best])
    return found


def echo_ranges(text: str, prompt: str, n: int = ECHO_RUN) -> list[tuple[int, int]]:
    """Character ranges of `text` covered by runs of `n`+ consecutive words that also occur in `prompt`
    (compared with `textsim.fold`). Merged and sorted."""
    tw = list(WORD.finditer(text))
    out: list[tuple[int, int]] = []
    for i in shared_grams([m.group(0) for m in tw], WORD.findall(prompt), n):
        a, b = tw[i].start(), tw[i + n - 1].end()
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def splice(draft: str, samples_dir: Path, exclude: frozenset[int] = frozenset(),
           prompts: dict[int, str] | None = None) -> Spliced:
    """`exclude`: samples that never count as copied (the task). `prompts`: the prompt behind each drawn sample."""
    samples = _Samples(samples_dir)
    segments: list[Segment] = []
    errors: list[str] = []
    pos = 0
    for m in TAG.finditer(draft):
        a, quote = {k: int(v) for k, v in _ATTR.findall(m["attrs"])}, m["quote"]
        offsets = {"c0", "c1"} <= a.keys()
        if "gen" not in a or quote is None and not offsets:
            continue  # half a tag: the text around it is handled below
        segments.append(Segment(_STRAY.sub("", draft[pos:m.start()]), None))
        pos = m.end()
        if quote or not offsets:
            segments += _resolve(samples, a["gen"], quote, a.get("n", 1), exclude) if quote else []
        elif 0 <= a["c0"] < a["c1"] <= len(samples[a["gen"]]):
            segments.append(Segment(samples[a["gen"]][a["c0"]:a["c1"]], a["gen"], a["c0"]))
        else:
            errors.append(f"{m.group(0)}: no such passage. Quote it instead: <copy gen={a['gen']}>the passage</copy>")
    segments.append(Segment(_STRAY.sub("", draft[pos:]), None))
    segments = [s for s in segments if s.text]

    echo = {g: echo_ranges(samples[g], prompts[g]) for g in {s.source for s in segments} & set(prompts or ())}
    for s in segments:
        s.echo = [(max(a - s.start, 0), min(b - s.start, len(s.text))) for a, b in echo.get(s.source, ())
                  if a < s.start + len(s.text) and b > s.start] or None
    text = "".join(s.text for s in segments)
    return Spliced(text, segments, errors, *_copy_rate(segments, text, exclude))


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
    spans = token_spans(text)
    hit = echoed = 0
    for a, b in spans:
        if sum(copied[a:b]) * 2 >= b - a:
            hit += 1
        elif sum(echo[a:b]) * 2 >= b - a:
            echoed += 1
    return hit / len(spans), len(spans), echoed


def own_words(sp: Spliced, exclude: frozenset[int] = frozenset()) -> dict:
    """Where the planner's own words sit, which the overall copy rate hides: its longest unbroken stretch,
    and its share of the words in the paragraph where that share is highest."""
    copied, _ = copied_mask(sp.segments, exclude)
    longest, start, run, worst, worst_text = (0, ""), 0, 0, 0.0, ""
    for para in re.finditer(r"[^\n]+", sp.text):
        run = own = n = 0  # a stretch ends with its paragraph
        for w in WORD.finditer(sp.text, para.start(), para.end()):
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


def own_stretches(sp: Spliced, exclude: frozenset[int] = frozenset()) -> list[str]:
    """Every unbroken stretch of words that counts as the planner's, in the order of the text."""
    copied, _ = copied_mask(sp.segments, exclude)
    out, last = [], None  # the words before and after a stretch are not in it, so neither is the space between
    for w in WORD.finditer(sp.text):
        if sum(copied[w.start():w.end()]) * 2 >= w.end() - w.start():
            last = None
        elif last is not None and "\n" not in sp.text[last[1]:w.start()]:
            last[1] = w.end()
        else:
            last = [w.start(), w.end()]
            out.append(last)
    return [sp.text[a:b] for a, b in out]


def render_ansi(sp: Spliced, prompt_ids: set[int]) -> str:
    """Terminal view: base-model text plain, user-supplied text cyan, the planner's own words yellow."""
    out = []
    for s in sp.segments:
        if s.source is None:
            out.append(f"\x1b[33m{s.text}\x1b[0m")
        elif s.source in prompt_ids:
            out.append(f"\x1b[36m{s.text}\x1b[0m")
        else:
            out.append(s.text)
    return "".join(out)
