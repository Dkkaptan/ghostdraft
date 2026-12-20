"""Compare a text with a source it must not echo: shared word runs, must-keep items, sentence plan.

Used by `ghostdraft paraphrase`: on the brief (notes must not reuse the source's wording), on sample
prompts (the base model must not be handed the source's sentences), and on the final text (did the
source's wording or sentence plan survive). Everything here is a measurement or a guard; nothing
here changes what the splicer counts as copied.
"""

from __future__ import annotations

import re

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"'})
_WORD = re.compile(r"\w+(?:'\w+)*")
_SENT = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")

# Function words of four letters or more, dropped before sentences are compared. Shorter words are
# dropped by length, which also covers most Turkish and other-language function words.
_STOP = frozenset("""
about above after again against also among another because been before being below between both
could does doing down during each even every from further have having here into itself just like
made make makes many more most much must never once only other over same should some such than that
their them then there these they this those though through under until very were what when where
which while will with within without would your yours really still quite rather
""".split())


def norm(text: str) -> str:
    """Curly quotes and apostrophes as straight ones, so a check does not fail on typography alone."""
    return text.translate(_QUOTES)


def words(text: str) -> list[str]:
    return _WORD.findall(norm(text).lower())


def _mask(text: str, items: list[str], marker: str) -> str:
    """Replace each must-keep item with a marker word, so a shared run never bridges a protected item."""
    t = norm(text)
    for it in sorted((norm(i) for i in items if i and i.strip()), key=len, reverse=True):
        t = t.replace(it, f" {marker} ")
    return t


def longest_shared_run(text: str, source: str, keep: list[str] = ()) -> tuple[int, str]:
    """Longest run of consecutive words that `text` and `source` share, ignoring must-keep items.

    Returns (number of words, the run as text)."""
    a = words(_mask(text, list(keep), "zzkeepa"))
    b = words(_mask(source, list(keep), "zzkeepb"))
    best, end = 0, 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best, end = cur[j], i
        prev = cur
    return best, " ".join(a[end - best:end])


def shared_ngrams(text: str, source: str, n: int, keep: list[str] = ()) -> list[str]:
    """Every n-word run of `text` that also occurs in `source` (must-keep items excluded)."""
    a = words(_mask(text, list(keep), "zzkeepa"))
    b = words(_mask(source, list(keep), "zzkeepb"))
    grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return [" ".join(a[i:i + n]) for i in range(len(a) - n + 1) if tuple(a[i:i + n]) in grams]


def shared_word_share(text: str, source: str, n: int = 5, keep: list[str] = ()) -> float:
    """Share of `text`'s words that sit inside a run of `n`+ consecutive words also found in `source`
    (must-keep items excluded). 0 = no phrasing reused; the source compared with itself gives 1."""
    a = words(_mask(text, list(keep), "zzkeepa"))
    b = words(_mask(source, list(keep), "zzkeepb"))
    if not a:
        return 0.0
    grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    covered = [False] * len(a)
    for i in range(len(a) - n + 1):
        if tuple(a[i:i + n]) in grams:
            covered[i:i + n] = [True] * n
    return sum(covered) / len(a)


def missing_items(text: str, items: list[str]) -> list[str]:
    """Must-keep items that do not occur in `text` (exact, except for curly versus straight quotes)."""
    t = norm(text)
    return [i for i in items if i and norm(i) not in t]


def sentences(text: str, min_words: int = 4) -> list[str]:
    """Sentences of at least `min_words` words; shorter lines (headings) are left out."""
    return [s.strip() for s in _SENT.split(text) if s and len(words(s)) >= min_words]


def _stems(sentence: str) -> frozenset[str]:
    return frozenset(w[:5] for w in words(sentence) if len(w) >= 4 and w not in _STOP)


def plan_similarity(text: str, source: str, threshold: float = 0.2) -> dict:
    """How far `text` follows the source sentence by sentence, whatever the wording.

    Each sentence is matched to its most similar source sentence (Jaccard on 5-letter stems of content
    words, which survives synonym-light rewording and works across inflections).
    * one_to_one: share of source sentences that have a mutual best match in `text`. Near 1 means
      the source was rewritten sentence by sentence.
    * order: Kendall's tau between the positions of matched pairs. Near 1 means the source's order
      of points was kept; near 0, the order was rebuilt. None when fewer than 3 pairs match.
    """
    ts, ss = sentences(text), sentences(source)
    tst, sst = [_stems(s) for s in ts], [_stems(s) for s in ss]

    def jac(x: frozenset, y: frozenset) -> float:
        return len(x & y) / len(x | y) if x and y else 0.0

    sim = [[jac(x, y) for y in sst] for x in tst]
    best_t = [max(range(len(ss)), key=lambda j: row[j]) if ss else None for row in sim]
    best_s = [max(range(len(ts)), key=lambda i: sim[i][j]) if ts else None for j in range(len(ss))]
    pairs = [(i, j) for i, j in enumerate(best_t)
             if j is not None and sim[i][j] >= threshold and best_s[j] == i]
    order = None
    if len(pairs) >= 3:
        conc = disc = 0
        for k in range(len(pairs)):
            for m in range(k + 1, len(pairs)):
                d = (pairs[k][0] - pairs[m][0]) * (pairs[k][1] - pairs[m][1])
                conc += d > 0
                disc += d < 0
        order = round((conc - disc) / (conc + disc), 2) if conc + disc else None
    return {
        "sentences": len(ts), "source_sentences": len(ss), "pairs": len(pairs),
        "one_to_one": round(len(pairs) / len(ss), 2) if ss else None,
        "order": order,
    }
