"""Compare a text with a source it must not echo: shared word runs, must-keep items, sentence plan.

Used by `ghostdraft paraphrase`: on the request made from the source (it must not reuse the source's
wording) and on the final text (did the source's wording or sentence plan survive). Everything here is a measurement or a guard; nothing
here changes what the splicer counts as copied.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"'})
# A decimal, price, date or time is one word ("24,5", "1.250,00", "29/10/2026"); combining accents belong to their letter.
WORD = re.compile(r"\d+(?:[.,:/]\d+)+|[\w\u0300-\u036f]+(?:['’][\w\u0300-\u036f]+)*")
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
    """Straight quotes and composed letters, so a check does not fail on typography alone."""
    return unicodedata.normalize("NFC", text).translate(_QUOTES)


def words(text: str) -> list[str]:
    return [w.lower().replace("i\u0307", "i") for w in WORD.findall(norm(text))]  # "İ".lower() is two characters


def fold(word: str) -> str:
    """The form in which two spellings of a word are equal: KİRA ARTIŞI and kira artışı, ’ and ', é in one or two characters."""
    w = unicodedata.normalize("NFKD", word.lower().replace("ı", "i").replace("’", "'"))
    return "".join(c for c in w if not unicodedata.combining(c))


def shared_grams(a: list[str], b: list[str], n: int) -> list[int]:
    """Positions in the word list `a` where a run of `n` words starts that also occurs in `b`."""
    a, b = [fold(w) for w in a], [fold(w) for w in b]
    grams = {tuple(b[i:i + n]) for i in range(len(b) - n + 1)}
    return [i for i in range(len(a) - n + 1) if tuple(a[i:i + n]) in grams]


def _mask(text: str, items: list[str], marker: str) -> str:
    """Replace each must-keep item with a marker word, so a shared run never bridges a protected item."""
    t = norm(text)
    for it in sorted((norm(i) for i in items if i and i.strip()), key=len, reverse=True):
        t = re.sub(rf"(?<!\w){re.escape(it)}(?!\w)", f" {marker} ", t)  # whole words: "no" is not in "know"
    return t


def longest_shared_run(text: str, source: str, keep: list[str] = ()) -> tuple[int, str]:
    """Longest run of consecutive words that `text` and `source` share, ignoring must-keep items.

    Returns (number of words, the run as text)."""
    a = words(_mask(text, list(keep), "zzkeepa"))
    b = words(_mask(source, list(keep), "zzkeepb"))
    m = difflib.SequenceMatcher(None, [fold(w) for w in a], [fold(w) for w in b], autojunk=False).find_longest_match()
    return m.size, " ".join(a[m.a:m.a + m.size])


def shared_ngrams(text: str, source: str, n: int, keep: list[str] = ()) -> list[str]:
    """Every n-word run of `text` that also occurs in `source` (must-keep items excluded)."""
    a = words(_mask(text, list(keep), "zzkeepa"))
    b = words(_mask(source, list(keep), "zzkeepb"))
    return [" ".join(a[i:i + n]) for i in shared_grams(a, b, n)]


def missing_items(text: str, items: list[str]) -> list[str]:
    """Must-keep items that do not occur in `text` (exact, except for typography: see `norm`)."""
    t = norm(text)
    return [i for i in items if i and norm(i) not in t]


def sentences(text: str, min_words: int = 4) -> list[str]:
    """Sentences of at least `min_words` words; shorter lines (headings) are left out."""
    return [s.strip() for s in _SENT.split(norm(text)) if s and len(words(s)) >= min_words]


def _stems(sentence: str) -> frozenset[str]:
    return frozenset(fold(w)[:5] for w in words(sentence) if len(w) >= 4 and w not in _STOP)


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
