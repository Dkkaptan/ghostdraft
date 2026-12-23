"""Splicer and batch-locate tests. No GPU or network needed.

    uv run python -m unittest discover tests
"""

import re
import tempfile
import unittest
from pathlib import Path

from ghostdraft.prompts import build_system_prompt
from ghostdraft.splice import locate_spans, offset_form, sample_path, splice

S2 = "When prices rise faster than wages, governments are tempted to cap rents.\nLandlords then sell up."
S3 = "Kira artışı sınırı %25 idi; enflasyon ise %85'e yaklaşıyordu. The government acted. The government waited."


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        for gen, text in ((1, "the task"), (2, S2), (3, S3)):
            sample_path(self.dir, gen).write_text(text, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def tag(self, gen: int, text: str, src: str) -> str:
        c0 = src.index(text)
        return f"<copy gen={gen} c0={c0} c1={c0 + len(text)}/>"


class OffsetTags(Base):
    def test_resolves_exactly_as_before(self) -> None:
        sp = splice("A " + self.tag(2, "governments are tempted", S2) + " B", self.dir)
        self.assertEqual(sp.text, "A governments are tempted B")
        self.assertEqual(sp.errors, [])
        self.assertEqual([s.source for s in sp.segments], [None, 2, None])

    def test_offsets_are_characters_not_bytes(self) -> None:
        sp = splice(self.tag(3, "enflasyon ise %85'e", S3), self.dir)
        self.assertEqual(sp.text, "enflasyon ise %85'e")

    def test_bad_offsets_and_missing_sample_are_errors(self) -> None:
        sp = splice("<copy gen=2 c0=5 c1=99999/> <copy gen=9 c0=0 c1=3/>", self.dir)
        self.assertEqual(len(sp.errors), 2)
        self.assertIn("offsets outside", sp.errors[0])
        self.assertIn("no sample gen_0009.txt", sp.errors[1])
        self.assertEqual(sp.copy_rate, 0.0)


class QuoteTags(Base):
    def test_exact_quote_resolves_and_counts(self) -> None:
        q = "governments are tempted to cap rents."
        sp = splice(f"<copy gen=2>{q}</copy>", self.dir)
        self.assertEqual(sp.errors, [])
        self.assertEqual(sp.text, q)
        self.assertEqual(sp.copy_rate, 1.0)
        self.assertEqual(sp.segments[0].start, S2.index(q))

    def test_quote_across_a_line_break(self) -> None:
        q = "cap rents.\nLandlords"
        self.assertEqual(splice(f"<copy gen=2>{q}</copy>", self.dir).errors, [])

    def test_near_misses_fail_and_count_as_not_copied(self) -> None:
        near_misses = [
            "governments are tempted to cap rent.",      # one character dropped
            "governments are tempted to cap Rents.",     # one character changed
            "governments  are tempted to cap rents.",    # extra space
            "cap rents. Landlords",                      # line break written as a space
            "cap rents.\r\nLandlords",                   # different line ending
            "governments\u00a0are tempted",             # non-breaking space
            "wages,  governments",                       # space doubled at a join
            "Landlords then sell up.\n",                 # trailing line break the sample lacks
        ]
        for q in near_misses:
            with self.subTest(q=q):
                self.assertNotIn(q, S2)  # the fixture really is a near miss
                draft = f"<copy gen=2>{q}</copy>"
                sp = splice(draft, self.dir)
                self.assertEqual(len(sp.errors), 1, sp.errors)
                self.assertIn("not verbatim", sp.errors[0])
                self.assertEqual(sp.copy_rate, 0.0)
                self.assertEqual(sp.text, draft)  # left in place as literal text
                self.assertIsNone(sp.segments[0].source)

    def test_error_says_where_the_quote_diverges(self) -> None:
        sp = splice("<copy gen=2>governments are tempted to cap Rents.</copy>", self.dir)
        self.assertIn("the first 31 of 37 chars match", sp.errors[0])

    def test_error_points_at_the_right_sample(self) -> None:
        sp = splice("<copy gen=3>Landlords then sell up.</copy>", self.dir)
        self.assertIn("gen=2", sp.errors[0])
        self.assertEqual(sp.copy_rate, 0.0)

    def test_empty_quote_and_missing_sample(self) -> None:
        sp = splice("<copy gen=2></copy><copy gen=9>x</copy>", self.dir)
        self.assertIn("empty quote", sp.errors[0])
        self.assertIn("no sample gen_0009.txt", sp.errors[1])

    def test_nth_occurrence(self) -> None:
        q = "The government"
        first, second = S3.index(q), S3.index(q, S3.index(q) + 1)
        self.assertEqual(splice(f"<copy gen=3>{q}</copy>", self.dir).segments[0].start, first)
        self.assertEqual(splice(f"<copy gen=3 n=2>{q}</copy>", self.dir).segments[0].start, second)
        self.assertIn("occurs 2 time", splice(f"<copy gen=3 n=3>{q}</copy>", self.dir).errors[0])

    def test_excluded_sample_resolves_but_does_not_count(self) -> None:
        sp = splice("<copy gen=1>the task</copy>", self.dir, exclude=frozenset({1}))
        self.assertEqual((sp.text, sp.errors, sp.copy_rate), ("the task", [], 0.0))

    def test_unclosed_tag_is_reported_and_does_not_swallow_the_next(self) -> None:
        sp = splice("<copy gen=2>When prices <copy gen=2>Landlords</copy>", self.dir)
        self.assertTrue(sp.text.endswith("Landlords"))
        self.assertEqual(sp.segments[-1].source, 2)
        self.assertEqual(len(sp.errors), 1)
        self.assertIn("malformed or unclosed", sp.errors[0])

    def test_malformed_offset_tag_is_reported(self) -> None:
        sp = splice("text <copy gen=2 c0=3/> more", self.dir)
        self.assertIn("malformed or unclosed", sp.errors[0])


class MixedAndRoundTrip(Base):
    def test_mixed_draft_splices_in_document_order(self) -> None:
        draft = ("<copy gen=2>When prices rise</copy> X " + self.tag(3, "The government acted.", S3)
                 + " Y <copy gen=2>Landlords then sell up.</copy>")
        sp = splice(draft, self.dir)
        self.assertEqual(sp.errors, [])
        self.assertEqual(sp.text, "When prices rise X The government acted. Y Landlords then sell up.")
        self.assertEqual([s.source for s in sp.segments], [2, None, 3, None, 2])

    def test_offset_form_round_trips(self) -> None:
        draft = "<copy gen=2>When prices rise</copy>, then <copy gen=3 n=2>The government</copy> waited."
        sp = splice(draft, self.dir)
        canon = offset_form(sp)
        self.assertNotIn("</copy>", canon)
        again = splice(canon, self.dir)
        self.assertEqual((again.text, again.copy_rate, again.errors), (sp.text, sp.copy_rate, []))


class BatchLocate(Base):
    def test_one_bad_span_does_not_hide_the_others(self) -> None:
        spans = [
            {"gen": 2, "text": "When prices rise"},
            {"gen": 2, "text": "When prices soar"},    # not in the sample
            {"gen": 9, "text": "anything"},            # no such sample
            {"gen": 3, "text": "enflasyon ise"},
        ]
        report, found = locate_spans(self.dir, spans)
        lines = report.splitlines()
        self.assertEqual(found, 2)
        self.assertTrue(lines[0].startswith("1. <copy gen=2 c0=0 c1=16/>"))
        self.assertTrue(lines[1].startswith("2. NOT FOUND in gen=2"))
        self.assertTrue(lines[2].startswith("3. ERROR: no sample gen=9"))
        self.assertTrue(lines[3].startswith("4. <copy gen=3 "))
        self.assertIn("2 of 4 not resolved", report)

    def test_returned_tags_splice_back_to_the_text(self) -> None:
        spans = [{"gen": 2, "text": "governments are tempted"}, {"gen": 3, "text": "%85'e yaklaşıyordu."}]
        report, _ = locate_spans(self.dir, spans)
        tags = re.findall(r"<copy gen=\d+ c0=\d+ c1=\d+/>", report)
        self.assertEqual([splice(t, self.dir).text for t in tags], [s["text"] for s in spans])

    def test_repeated_phrase_lists_every_occurrence(self) -> None:
        report, found = locate_spans(self.dir, [{"gen": 3, "text": "The government"}])
        self.assertEqual(found, 1)
        self.assertEqual(len(re.findall(r"<copy ", report)), 2)
        self.assertIn("2 occurrences", report)

    def test_gen_given_as_a_string_still_works(self) -> None:
        _, found = locate_spans(self.dir, [{"gen": "2", "text": "Landlords"}])
        self.assertEqual(found, 1)


class Prompt(unittest.TestCase):
    def test_both_modes_render_without_leftover_fields(self) -> None:
        for tags, needle in (("offset", "ONE `locate`"), ("quote", "<copy gen=7>When prices")):
            with self.subTest(tags=tags):
                p = build_system_prompt(0.75, 30, [], tags=tags)
                self.assertIn(needle, p)
                self.assertIsNone(re.search(r"\{[a-z_]+\}", p))
        self.assertNotIn("c0=120", build_system_prompt(0.75, 30, [], tags="quote"))


class PromptEcho(unittest.TestCase):
    """A copied stretch that repeats 6+ words of its sample's prompt counts as the orchestrator's words."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.sample = "Rents usually go up and the people who put up with the noise never get the quiet. Sad."
        sample_path(self.dir, 2).write_text(self.sample, encoding="utf-8")
        self.prompt = "Notes: rents usually go up; the people who put up with the noise for decades lose out."

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_echo_ranges(self) -> None:
        from ghostdraft.splice import echo_ranges
        r = echo_ranges(self.sample, self.prompt)
        self.assertEqual([self.sample[a:b] for a, b in r], ["the people who put up with the noise"])
        self.assertEqual(echo_ranges(self.sample, "nothing in common here at all, friends"), [])

    def test_echo_lowers_the_copy_rate_but_still_resolves(self) -> None:
        draft = f"<copy gen=2>{self.sample}</copy>"
        plain = splice(draft, self.dir)
        echoed = splice(draft, self.dir, prompts={2: self.prompt})
        self.assertEqual(echoed.text, plain.text)
        self.assertEqual(echoed.errors, [])
        self.assertEqual(plain.copy_rate, 1.0)
        self.assertLess(echoed.copy_rate, 0.7)
        self.assertGreater(echoed.echoed, 5)

    def test_prompts_without_that_sample_change_nothing(self) -> None:
        draft = f"<copy gen=2>{self.sample}</copy>"
        self.assertEqual(splice(draft, self.dir, prompts={7: self.prompt}).copy_rate, 1.0)


class BrokenWords(unittest.TestCase):
    def test_half_words_are_found_and_completed_cuts_are_not(self) -> None:
        import tempfile
        from ghostdraft.splice import broken_words
        with tempfile.TemporaryDirectory() as tmp:
            sample_path(Path(tmp), 2).write_text("Still, they walked on.", encoding="utf-8")

            def check(draft: str) -> int:
                return len(broken_words(splice(draft, Path(tmp)), Path(tmp)))
            self.assertEqual(check("<copy gen=2 c0=0 c1=3/> So I read"), 1)
            self.assertEqual(check("Then <copy gen=2 c0=2 c1=5/> more"), 1)
            self.assertEqual(check("They <copy gen=2 c0=12 c1=16/>ing home"), 0)
            self.assertEqual(check("<copy gen=2 c0=0 c1=22/>"), 0)


class OwnWords(unittest.TestCase):
    def test_longest_stretch_and_worst_paragraph(self) -> None:
        from ghostdraft.splice import Segment, Spliced, own_words
        borrowed, mine = "one two three four five six seven eight nine ten", "my own few words here"
        segs = [Segment(borrowed + " ", 3), Segment("and ", None), Segment(borrowed, 4), Segment("\n\n", None),
                Segment(borrowed + " ", 5), Segment(mine + " ", None), Segment(borrowed, 5)]
        o = own_words(Spliced("".join(s.text for s in segs), segs, [], 0.8, 40))
        self.assertEqual((o["longest_run"], o["longest_run_text"]), (5, mine))
        self.assertEqual(o["worst_paragraph"], 0.2)

    def test_excluded_and_echoed_words_are_the_planners(self) -> None:
        from ghostdraft.splice import Segment, Spliced, own_words
        segs = [Segment("alpha beta gamma ", 1), Segment("delta epsilon", 2, echo=[(0, 5)])]
        o = own_words(Spliced("alpha beta gamma delta epsilon", segs, [], 0.2, 5), frozenset({1}))
        self.assertEqual((o["longest_run"], o["worst_paragraph"]), (4, 0.0))


if __name__ == "__main__":
    unittest.main()
