"""ghostdraft paraphrase: text checks, the brief, the task made from it, the content check. No GPU or network.

    uv run python -m unittest discover tests
"""

import unittest

from ghostdraft import textsim
from ghostdraft.paraphrase import (
    arrange, check_brief, core_limit, paraphrase_checks, parse_brief, parse_review, render_task, review_message,
)

SOURCE = ("Over the past two decades, a number of cities have started tearing down urban highways rather than "
          "widening them. The best-known case is Seoul, which removed an elevated expressway in the early 2000s. "
          "Rochester, New York, filled in a sunken section of its Inner Loop. I think highway removal is mostly a "
          "good idea, but I am wary of how it is usually sold. \"Traffic adapts\" is true on average.")

# A sentence-by-sentence rewrite: new words, same plan.
REWRITE = ("In the last twenty years, several cities have begun demolishing urban motorways instead of expanding "
           "them. The most famous example is Seoul, which took down a raised expressway early in the 2000s. "
           "Rochester, New York, buried a sunken stretch of its Inner Loop. I believe removing highways is mostly "
           "sensible, but I distrust the way it is usually promoted. \"Traffic adapts\" holds on average.")


def brief(**over) -> dict:
    b = {"title": "Tearing out city motorways", "task": "Write a column weighing whether towns gain from this.",
         "stance": "mostly in favour", "order": "free", "headings": [],
         "core": [{"claim": "cities demolish motorways, Rochester among them", "limits": []},
                  {"claim": "author mostly in favour", "limits": ["distrusts the sales pitch"]},
                  {"claim": "drivers adjust", "limits": ["on average"]}],
         "optional": ["Seoul did it", "traffic finds other routes"],
         "must_keep": ["Rochester", "“Traffic adapts”"]}
    b.update(over)
    return b


class TextSim(unittest.TestCase):
    def test_longest_shared_run_ignores_must_keep_items(self) -> None:
        n, run = textsim.longest_shared_run("They filled in a sunken section of its Inner Loop.", SOURCE)
        self.assertEqual((n, run), (9, "filled in a sunken section of its inner loop"))
        n, _ = textsim.longest_shared_run("They filled in a sunken section of its Inner Loop.", SOURCE, ["Inner Loop"])
        self.assertEqual(n, 7)  # the run may not bridge the protected item

    def test_shared_ngrams(self) -> None:
        self.assertEqual(textsim.shared_ngrams("mostly a good idea, says everyone", SOURCE, 4), ["mostly a good idea"])
        self.assertEqual(textsim.shared_ngrams("a wholly different sentence here", SOURCE, 4), [])

    def test_missing_items_tolerates_curly_quotes_only(self) -> None:
        self.assertEqual(textsim.missing_items('he said "Traffic adapts" twice', ["“Traffic adapts”"]), [])
        self.assertEqual(textsim.missing_items("traffic adapts", ["Traffic adapts"]), ["Traffic adapts"])

    def test_plan_similarity_flags_a_sentence_by_sentence_rewrite(self) -> None:
        p = textsim.plan_similarity(REWRITE, SOURCE)
        self.assertGreaterEqual(p["one_to_one"], 0.8)
        self.assertEqual(p["order"], 1.0)
        backwards = " ".join(reversed(textsim.sentences(REWRITE)))
        self.assertLess(textsim.plan_similarity(backwards, SOURCE)["order"], 0)

    def test_plan_similarity_of_unrelated_text_is_zero(self) -> None:
        p = textsim.plan_similarity("Bread needs flour, water, salt and patience. Ovens vary a great deal.", SOURCE)
        self.assertEqual((p["pairs"], p["order"]), (0, None))


class Brief(unittest.TestCase):
    def test_parse_tolerates_a_code_fence_and_plain_claims(self) -> None:
        b = parse_brief('```json\n{"core": ["a point"]}\n```')
        self.assertEqual(b["core"], [{"claim": "a point", "limits": []}])
        self.assertEqual((b["optional"], b["must_keep"], b["headings"]), ([], [], []))

    def test_a_v1_brief_is_refused_with_the_reason(self) -> None:
        with self.assertRaisesRegex(ValueError, "V1"):
            parse_brief('{"sections": [], "units": [], "must_keep": []}')

    def test_clean_brief_passes(self) -> None:
        self.assertEqual(check_brief(brief(), SOURCE), [])

    def test_invented_must_keep_and_echoing_notes_are_caught(self) -> None:
        problems = check_brief(brief(must_keep=["Paris"], task="Say highway removal is mostly a good idea."), SOURCE)
        self.assertTrue(any("'Paris'" in p for p in problems))
        self.assertTrue(any("reuses the original's wording" in p for p in problems))

    def test_a_must_keep_item_only_optional_material_uses_is_caught(self) -> None:
        self.assertTrue(any("in no core claim" in p for p in check_brief(brief(must_keep=["Seoul"]), SOURCE)))

    def test_too_many_core_points_are_caught(self) -> None:
        many = [{"claim": f"point {k}", "limits": []} for k in range(7)]
        self.assertTrue(any("at most 4" in p for p in check_brief(brief(core=many), SOURCE)))
        self.assertEqual([core_limit("word " * n) for n in (100, 660, 5000)], [4, 6, 12])
        self.assertEqual(core_limit("word " * 100, headings=7), 7)  # each kept section needs a point

    def test_free_points_are_shuffled_and_a_sequence_is_not(self) -> None:
        core = [{"claim": f"point {k}", "limits": []} for k in range(4)]
        orders = {tuple(c["claim"] for c in arrange(brief(core=core), seed=k)["core"]) for k in range(20)}
        self.assertGreater(len(orders), 1)
        self.assertEqual(arrange(brief(core=core), 7), arrange(brief(core=core), 7))
        self.assertEqual(arrange(brief(core=core, order="sequence"), 7)["core"], core)

    def test_headings_are_dropped_unless_kept(self) -> None:
        b = brief(headings=["The case", "The catch"])
        self.assertNotIn("The case", render_task(arrange(b, 1)))
        kept = arrange(b, 1, keep_headings=True)
        self.assertEqual((kept["order"], kept["core"]), ("sequence", b["core"]))
        self.assertIn("The catch", kept["must_keep"])
        self.assertIn("## Headings, in this order", render_task(kept))

    def test_task_separates_fixed_from_optional(self) -> None:
        md = render_task(arrange(brief(), 1), "British spelling.", 300)
        self.assertTrue(md.startswith("Paraphrase task: Tearing out city motorways"))
        fixed, optional = md.split("## Material you may use")
        self.assertIn("- drivers adjust\n  - limit: on average", fixed)
        self.assertIn("Seoul did it", optional)
        for want in ("Write a column", "British spelling.", "about 300 words", "`Rochester`"):
            self.assertIn(want, md)

    def test_instructions_outrank_the_original_format(self) -> None:
        self.assertNotIn("instructions win", render_task(arrange(brief(), 1)))
        md = render_task(arrange(brief(), 1), "Make it a YouTube script.")
        self.assertLess(md.index("instructions win"), md.index("## Requester's instructions"))

    def test_paraphrase_checks(self) -> None:
        c = paraphrase_checks(REWRITE, SOURCE, ["Seoul", "Inner Loop", "“Traffic adapts”"])
        self.assertEqual(c["must_keep_missing"], [])
        self.assertGreaterEqual(c["plan"]["one_to_one"], 0.8)


class CopyFloor(unittest.TestCase):
    def test_min_copy_accepts_shares_and_percentages(self) -> None:
        import argparse
        from ghostdraft.paraphrase import fraction
        self.assertEqual([fraction("0.8"), fraction("80"), fraction("80%"), fraction("65")], [0.8, 0.8, 0.8, 0.65])
        for bad in ("0", "100", "1", "-5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                fraction(bad)

    def test_floor_appears_in_the_prompt_only_when_set(self) -> None:
        plain, floored = prompt(0.75, 20), prompt(0.75, 20, min_copy=0.85, extra_budget=10)
        self.assertNotIn("HARD COPY FLOOR", plain)
        self.assertIn("HARD COPY FLOOR: 85%", floored)
        self.assertIn("About 85% of the submission", floored)  # the target is raised to the floor
        self.assertIn("About 75% of the submission", prompt(0.75, 20, min_copy=0.6))


def prompt(*a, **kw) -> str:
    from ghostdraft.prompts import build_paraphrase_prompt
    return build_paraphrase_prompt(*a, **kw, prompt_run=8, final_block=8, rounds=2)


class Prompt(unittest.TestCase):
    def test_it_is_the_construction_prompt_plus_an_addition(self) -> None:
        from ghostdraft.prompts import build_system_prompt
        self.assertTrue(prompt(0.75, 30).startswith(build_system_prompt(0.75, 30, [], brief=True, tags="offset")))


class Review(unittest.TestCase):
    TEXT = "Paris did it in 1999. I like the idea, “mostly”."

    def problems(self, *entries: dict) -> list[dict]:
        import json
        return parse_review(json.dumps({"problems": list(entries)}), self.TEXT, SOURCE, brief()["core"])

    def test_only_problems_that_can_be_located_count(self) -> None:
        got = self.problems({"type": "missing", "point": 3, "quote": None, "note": "nothing on drivers"},
                            {"type": "missing", "point": 9, "note": "no such point"},
                            {"type": "invented", "point": None, "quote": "Paris did it in 1999", "note": "not there"},
                            {"type": "invented", "quote": "Rome did it", "note": "misquoted"},
                            {"type": "changed", "point": 2, "quote": '"mostly"', "note": "curly quotes are fine"},
                            {"type": "style", "quote": "Paris", "note": "not a type"})
        self.assertEqual([x["type"] for x in got], ["missing", "invented", "changed"])
        self.assertEqual(got[0]["claim"], "drivers adjust")

    def test_a_note_never_carries_the_source_to_the_writer(self) -> None:
        got = self.problems({"type": "invented", "quote": "Paris", "note": "it removed an elevated expressway in the early 2000s"})
        self.assertNotIn("expressway", review_message(got, 1, 5))

    def test_message_depends_on_the_sample_calls_left(self) -> None:
        got = self.problems({"type": "invented", "quote": "Paris", "note": "x"})
        self.assertIn("Repair by drawing again", review_message(got, 1, 5))
        self.assertIn("used up", review_message(got, 2, 0))


if __name__ == "__main__":
    unittest.main()
