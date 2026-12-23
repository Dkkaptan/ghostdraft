"""ghostdraft grade: the formula, quote lookup, joins and score card. No model calls."""

import json
import tempfile
import types
import unittest
from pathlib import Path

from ghostdraft.grade import GRADE_FILE, Inputs, compute, find_quote, joins_of, render_grade
from ghostdraft.splice import Segment, Spliced

TEXT = ("Cities used to answer congestion with more lanes. Lately, quite a few have done the reverse and pulled "
        "their downtown motorways out altogether. Seoul is the example everyone cites. My own view? On balance "
        "it is a decent policy. What bothers me is the sales pitch, which tends to promise more than any city can "
        "honestly deliver, and glosses over who pays.")


def inputs(text: str = TEXT, keep=(), joins=(), fmt="paraphrase") -> Inputs:
    return Inputs(Path("."), "source", text, "", "", list(keep), list(joins), fmt)


def judgment(claims=(), stance="same", facts=(), additions=(), faults=(), **more) -> dict:
    return {"claims": list(claims), "stance": {"verdict": stance}, "facts": list(facts),
            "additions": list(additions), "faults": list(faults), **more}


def claim(verdict: str, quote: str = "Seoul is the example everyone cites", core: bool = True) -> dict:
    return {"claim": "x", "core": core, "verdict": verdict, "quote": None if verdict == "missing" else quote}


def mult(j: dict, inp: Inputs | None = None) -> dict:
    return compute(j, inp or inputs())["multipliers"]


class Quotes(unittest.TestCase):
    def test_typography_case_and_spacing_are_ignored(self):
        t = "He said “no” — then  left."
        s, e = find_quote(t, 'said "no" - then left')
        self.assertEqual(t[s:e], "said “no” — then  left")

    def test_ellipsis_and_missing(self):
        self.assertIsNotNone(find_quote(TEXT, "Cities used to answer ... more lanes"))
        self.assertIsNone(find_quote(TEXT, "a sentence that is not there"))
        self.assertIsNone(find_quote(TEXT, ""))

    def test_turkish_capitals_keep_positions(self):
        t = "İstanbul'da yol kaldırıldı."
        s, e = find_quote(t, "yol kaldırıldı")
        self.assertEqual(t[s:e], "yol kaldırıldı")


class Formula(unittest.TestCase):
    def test_clean_run_scores_100(self):
        self.assertEqual(compute(judgment(claims=[claim("kept")]), inputs())["score"], 100)

    def test_weakened_claim_and_faults(self):
        faults = [{"quote": "My own view?", "type": "seam"}, {"quote": "Lately,", "type": "repetition"}]
        r = compute(judgment(claims=[claim("kept")] * 5 + [claim("weakened")], faults=faults), inputs())
        self.assertAlmostEqual(r["multipliers"]["meaning"], (5.6 / 6) ** 2, places=3)
        self.assertAlmostEqual(r["multipliers"]["fluency"], 1 - 0.10 * 1.5 / r["fluency"]["words"] * 100, places=3)

    def test_reversed_stance_is_zero_but_one_contradicted_claim_is_not(self):
        self.assertEqual(compute(judgment(claims=[claim("kept")], stance="reversed"), inputs())["score"], 0)
        self.assertAlmostEqual(mult(judgment(claims=[claim("kept")] * 4 + [claim("contradicted")]))["meaning"],
                               0.64 * 0.75, places=3)

    def test_details_do_not_count(self):
        self.assertEqual(mult(judgment(claims=[claim("kept"), claim("missing", core=False)]))["meaning"], 1)

    def test_inventions_and_facts(self):
        adds = [{"quote": "glosses over who pays", "kind": "major_claim"},
                {"quote": "which tends to promise more", "kind": "minor_claim"},
                {"quote": "Seoul is the example", "kind": "elaboration"},
                {"quote": "My own view?", "kind": "connective"}]
        facts = [{"fact": "early 2000s", "verdict": "missing"}]
        self.assertAlmostEqual(mult(judgment(claims=[claim("kept")], additions=adds, facts=facts))["meaning"],
                               0.75 * 0.95 * 0.9, places=3)

    def test_missing_must_keep_and_fact_not_counted_twice(self):
        j = judgment(claims=[claim("kept")], facts=[{"fact": "Inner Loop", "verdict": "missing"}])
        self.assertAlmostEqual(mult(j, inputs(keep=["Inner Loop"]))["meaning"], 0.9, places=3)

    def test_fluency_floor(self):
        self.assertEqual(mult(judgment(faults=[{"quote": "Cities", "type": "junk"}] * 20))["fluency"], 0.3)

    def test_unverified_labels_are_left_out(self):
        r = compute(judgment(claims=[claim("kept"), claim("missing"), claim("kept", "made up words")]), inputs())
        self.assertEqual((r["meaning"]["core_claims"], r["unverified"]), (2, 1))


class Narration(unittest.TestCase):
    def test_opening_and_spoken_fault_only_count_for_narration(self):
        j = judgment(faults=[{"quote": "My own view?", "type": "spoken"}],
                     opening={"verdict": "weak", "quote": "Cities used to answer congestion"})
        plain, spoken = compute(j, inputs()), compute(j, inputs(fmt="youtube"))
        self.assertNotIn("opening", plain["multipliers"])
        self.assertEqual((plain["fluency"]["faults"], spoken["fluency"]["faults"]), (0, 1))
        self.assertEqual(spoken["multipliers"]["opening"], 0.8)


class Joins(unittest.TestCase):
    SP = Spliced("Alpha beta. Gamma delta.", [Segment("Alpha beta.", 3), Segment(" ", None),
                                              Segment("Gamma delta.", 5)], [], 1.0, 6)

    def test_spaces_between_quotes_are_transparent(self):
        self.assertEqual(joins_of(self.SP), [(11, 12)])

    def test_fault_at_join(self):
        faults = [{"quote": "Gamma delta.", "type": "seam"}, {"quote": "Alpha", "type": "grammar"}]
        r = compute(judgment(faults=faults), inputs(text=self.SP.text, joins=[(11, 12)]))
        self.assertEqual(r["fluency"]["at_joins"], 1)

    def test_score_card_renders_from_the_cached_judgment(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            (data / "source.md").write_text("Alpha, then gamma.", encoding="utf-8")
            j = judgment(claims=[claim("kept", "Alpha beta.")], faults=[{"quote": "Gamma", "type": "seam"}])
            (data / GRADE_FILE).write_text(json.dumps({"model": "m", "judgment": j}), encoding="utf-8")
            run = types.SimpleNamespace(dir=Path(tmp), final=self.SP, task="", meta={})
            card = "\n".join(render_grade(run))
            self.assertIn("## Grade: 30 / 100", card)
            self.assertIn("1 of 1 at a join", card)


if __name__ == "__main__":
    unittest.main()
