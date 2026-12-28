"""<copy> tags and the copy rate. No GPU, network or model calls (the tokenizer is downloaded once).

    uv run python -m unittest discover tests
"""

import random
import re
import tempfile
import unicodedata
import unittest
from pathlib import Path

from ghostdraft import splice as S, textsim
from ghostdraft.prompts import build_system_prompt
from ghostdraft.splice import Segment, Spliced, echo_ranges, own_words, save_sample, splice, token_spans

S2 = "When prices rise faster than wages, governments are tempted to cap rents.\nLandlords then sell up."
S3 = "Kira artışı sınırı %25 idi; enflasyon ise %85'e yaklaşıyordu. The government acted. The government waited."
NASTY = ["İ", "ı", "I", "i", "ş", "s\u0327", "e\u0301", "🥹", "👩‍👩‍👧", "🫶🏽", "\r\n", "\n", "\u00a0", " ", " ", "’", "'", "“", "<", ">",
         "<b>", "copy gen=2", "a", "word", "%25", ".", ",", "ᚠ", "𝔊", "\ufeff", "\u200b"]


class Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for gen, text in ((1, "the task"), (2, S2), (3, S3)):
            save_sample(self.dir, gen, text)

    def q(self, text: str, gen: int = 2, **kw) -> Spliced:
        return splice(f"<copy gen={gen}>{text}</copy>", self.dir, **kw)

    def assertHonest(self, sp: Spliced) -> None:
        """Every credited character is byte for byte in its sample."""
        for s in sp.segments:
            if s.source is not None:
                src = S.sample_path(self.dir, s.source).read_text(encoding="utf-8")
                self.assertEqual(src[s.start:s.start + len(s.text)], s.text)


class QuoteTags(Base):
    def test_an_exact_quote_counts_in_full(self) -> None:
        for text in ("governments are tempted to cap rents.", "cap rents.\nLandlords", "wages"):
            sp = self.q(text)
            self.assertEqual((sp.text, sp.copy_rate, sp.segments[0].start), (text, 1.0, S2.index(text)))

    def test_a_changed_word_is_the_planners_and_the_rest_stays_borrowed(self) -> None:
        text = S2.split("\n")[0].replace("wages", "salaries")
        sp = self.q(text)
        self.assertEqual((sp.text, sp.errors), (text, []))
        self.assertEqual([s.text for s in sp.segments if s.source is None], ["salaries"])
        self.assertHonest(sp)

    def test_the_planners_own_sentence_earns_nothing(self) -> None:
        for text in ("Inflation erodes purchasing power, which forces families to make difficult choices.",
                     "It is on the corner of the two streets, and wages are low."):
            self.assertEqual(self.q(text).copy_rate, 0.0)

    def test_other_quote_marks_and_spaces_do_not_end_a_run(self) -> None:
        save_sample(self.dir, 4, "It’s a “good” idea –\nfor most of us here.")
        text = "It's a \"good\" idea - for most of us here."
        sp = self.q(text, 4)
        self.assertEqual(sp.text, text)  # as typed
        self.assertGreater(sp.copy_rate, 0.6)
        self.assertHonest(sp)

    def test_the_wrong_sample_number_is_put_right(self) -> None:
        self.assertEqual(self.q("governments are tempted to cap rents", gen=3).segments[0].source, 2)
        self.assertEqual(self.q("governments are tempted to cap rents", gen=99).copy_rate, 1.0)
        self.assertEqual({s.source for s in self.q("governments are tempted to raise rents", gen=3).segments}, {2, None})
        self.assertEqual(self.q("wages", gen=3).copy_rate, 0.0)  # too short to say where it is from

    def test_the_task_never_counts(self) -> None:
        save_sample(self.dir, 1, "Write about governments that are tempted to cap rents.")
        text = "governments that are tempted to cap rents"
        self.assertEqual(self.q(text, 1, exclude=frozenset({1})).copy_rate, 0.0)
        self.assertLess(self.q(text, 2, exclude=frozenset({1})).copy_rate, 1.0)

    def test_the_text_comes_out_as_typed_without_any_markup(self) -> None:
        for draft in ("<copy gen=2>When prices <copy gen=2>Landlords</copy>", "a </copy> b", "a <copy gen=2>b", "a <copy> b",
                      "<copy gen=2></copy>x", '<copy gen="2">When</copy> x', "<copy gen = 2 >When</copy>", "<copy gen=2 c0=3> x"):
            sp = splice(draft, self.dir)
            self.assertEqual((sp.text, sp.errors), (re.sub(r"</?copy[^<>]*>", "", draft), []), draft)
        self.assertEqual(splice("a <copyright> < b > c", self.dir).text, "a <copyright> < b > c")

    def test_nth_occurrence(self) -> None:
        q = "The government"
        first, second = S3.index(q), S3.rindex(q)
        self.assertEqual(self.q(q, 3).segments[0].start, first)
        for n in (2, 3):  # older drafts name the occurrence
            self.assertEqual(splice(f"<copy gen=3 n={n}>{q}</copy>", self.dir).segments[0].start, second)

    def test_any_quote_is_honest_and_kept(self) -> None:
        r = random.Random(4)
        for _ in range(300):
            src = save_sample(self.dir, 2, "".join(r.choice(NASTY) for _ in range(60)))
            a = r.randrange(len(src))
            text = src[a:a + r.randrange(1, 40)]
            if r.random() < .7:
                k = r.randrange(len(text))
                text = text[:k] + r.choice(NASTY) + text[k + 1:]
            if "<copy" in text or "copy gen" in text:
                continue
            sp = self.q(text)
            self.assertEqual(sp.text, text)
            self.assertHonest(sp)


class OldOffsetTags(Base):
    """Runs up to 1.1 used them, and their reports still have to work."""

    def tag(self, text: str, gen: int = 2, src: str = S2) -> str:
        return f"<copy gen={gen} c0={src.index(text)} c1={src.index(text) + len(text)}/>"

    def test_they_resolve_to_characters(self) -> None:
        sp = splice("A " + self.tag("governments are tempted") + " B " + self.tag("enflasyon ise %85'e", 3, S3), self.dir)
        self.assertEqual((sp.text, sp.errors), ("A governments are tempted B enflasyon ise %85'e", []))
        self.assertEqual([s.source for s in sp.segments], [None, 2, None, 3])

    def test_one_that_points_nowhere_is_an_error(self) -> None:
        for tag in ("<copy gen=2 c0=5 c1=99999/>", "<copy gen=9 c0=0 c1=3/>", "<copy gen=2 c0=5 c1=5/>"):
            self.assertEqual(len(splice(tag, self.dir).errors), 1, tag)


class CopyRate(Base):
    sample = "Rents usually go up and the people who put up with the noise never get the quiet. Sad."
    prompt = "Notes: rents usually go up; the people who put up with the noise for decades lose out."

    def test_a_wholly_borrowed_text_is_wholly_copied(self) -> None:
        r = random.Random(5)
        for _ in range(200):
            src = save_sample(self.dir, 2, "".join(r.choice(NASTY) for _ in range(40)))
            sp = splice(f"<copy gen=2 c0=0 c1={len(src)}/>", self.dir)
            self.assertEqual((sp.copy_rate, sp.tokens), (1.0, len(token_spans(src))))

    def test_what_repeats_the_prompt_is_the_planners(self) -> None:
        self.assertEqual([self.sample[a:b] for a, b in echo_ranges(self.sample, self.prompt)],
                         ["the people who put up with the noise"])
        save_sample(self.dir, 2, self.sample)
        sp = self.q(self.sample, prompts={2: self.prompt})
        self.assertLess(sp.copy_rate, 0.7)
        self.assertGreater(sp.echoed, 5)
        self.assertEqual(self.q(self.sample, prompts={7: self.prompt}).copy_rate, 1.0)

    def test_an_echo_counts_however_the_tags_cut_it(self) -> None:
        save_sample(self.dir, 2, self.sample)
        whole = self.q(self.sample, prompts={2: self.prompt}).copy_rate
        for k in range(1, len(self.sample)):
            draft = f"<copy gen=2>{self.sample[:k]}</copy><copy gen=2 c0={k} c1={len(self.sample)}/>"
            self.assertAlmostEqual(splice(draft, self.dir, prompts={2: self.prompt}).copy_rate, whole, delta=0.06)

    def test_an_echo_is_found_across_turkish_capitals_and_decomposed_letters(self) -> None:
        s = save_sample(self.dir, 2, "Kira artışı sınırı bu yıl da ılımlı kalmadı.")
        for prompt in ("KİRA ARTIŞI SINIRI BU YIL DA ILIMLI KALMADI.", unicodedata.normalize("NFD", s)):
            self.assertLess(self.q(s, prompts={2: prompt}).copy_rate, 0.1)

    def test_a_figure_is_one_word(self) -> None:
        for text in ("24.35", "24,5", "1.250,00", "29/10/2026", "15:30"):
            self.assertEqual(textsim.words(f"a {text} b"), ["a", text, "b"])
        # a spec that the base model took over from the notes stays its own
        self.assertEqual(echo_ranges("It is a 24.35 cm composite leather ball.", "24.35 cm composite leather cover"), [])


class OwnWords(unittest.TestCase):
    def test_longest_stretch_and_worst_paragraph(self) -> None:
        borrowed, mine = "one two three four five six seven eight nine ten", "my own few words here"
        segs = [Segment(borrowed + " ", 3), Segment("and ", None), Segment(borrowed, 4), Segment("\n\n", None),
                Segment(borrowed + " ", 5), Segment(mine + " ", None), Segment(borrowed, 5)]
        o = own_words(Spliced("".join(s.text for s in segs), segs, [], 0.8, 40))
        self.assertEqual((o["longest_run"], o["longest_run_text"], o["worst_paragraph"]), (5, mine, 0.2))

    def test_excluded_and_echoed_words_are_the_planners(self) -> None:
        segs = [Segment("alpha beta gamma ", 1), Segment("delta epsilon", 2, echo=[(0, 5)])]
        o = own_words(Spliced("alpha beta gamma delta epsilon", segs, [], 0.2, 5), frozenset({1}))
        self.assertEqual((o["longest_run"], o["worst_paragraph"]), (4, 0.0))


class OwnStretches(unittest.TestCase):
    def test_they_are_the_words_that_are_not_borrowed(self) -> None:
        from ghostdraft.splice import Segment, Spliced, own_stretches
        parts = [("My start, ", None), ("borrowed words here", 3), (" and my end.\nMine too. ", None), ("The task.", 1)]
        sp = Spliced("".join(t for t, _ in parts), [Segment(t, g, 0) for t, g in parts], [], 0.0, 0)
        self.assertEqual(own_stretches(sp, frozenset({1})), ["My start", "and my end", "Mine too. The task"])
        self.assertEqual(own_stretches(Spliced("", [], [], 0.0, 0)), [])


class Prompt(unittest.TestCase):
    def test_it_renders_without_leftover_fields(self) -> None:
        for documents in ([], [(2, "notes.md")]):
            p = build_system_prompt(0.75, 40, documents)
            self.assertIsNone(re.search(r"\{[a-z_]+\}", p))
            self.assertIn("75%", p)
            self.assertEqual("notes.md" in p, bool(documents))
            self.assertNotIn("MINIMUM", p)

    def test_the_prompt_gives_the_users_minimum_and_a_target_no_lower(self) -> None:
        p = build_system_prompt(0.75, 40, min_copy=0.85)
        self.assertIn("requires at least 85%", p)
        self.assertIn("About 85% of the wording", p)
        self.assertIn("About 90% of the wording", build_system_prompt(0.9, 40, min_copy=0.8))
        # apart from that paragraph, the prompt is the one of a run without a minimum
        self.assertEqual(re.sub(r"\nTHE MINIMUM\..*?\n(?=\n)", "", p, flags=re.S), build_system_prompt(0.85, 40))


if __name__ == "__main__":
    unittest.main()
