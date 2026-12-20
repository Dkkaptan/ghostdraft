"""ghostdraft paraphrase: text checks, brief checks, shuffling. No GPU or network needed.

    uv run python -m unittest discover tests
"""

import unittest

from ghostdraft import textsim
from ghostdraft.paraphrase import check_brief, paraphrase_checks, parse_brief, render_brief, shuffle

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
    b = {"title": "Tearing out city motorways", "sections": [{"heading": None, "role": "whole piece"}],
         "units": [{"section": 0, "claim": "cities demolish motorways", "support": [], "qualifiers": [], "after": []},
                   {"section": 0, "claim": "Seoul did it", "support": [], "qualifiers": [], "after": [0]},
                   {"section": 0, "claim": "author mostly in favour", "support": [], "qualifiers": [], "after": []}],
         "must_keep": ["Seoul", "Inner Loop", "“Traffic adapts”"]}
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
    def test_parse_tolerates_a_code_fence(self) -> None:
        b = parse_brief("```json\n" + '{"sections": [], "units": [], "must_keep": []}' + "\n```")
        self.assertEqual(b["sections"][0]["heading"], None)  # an empty form becomes one unheaded section

    def test_clean_brief_passes(self) -> None:
        self.assertEqual(check_brief(brief(), SOURCE), [])

    def test_invented_must_keep_and_echoing_notes_are_caught(self) -> None:
        b = brief(must_keep=["Seoul", "Paris"])
        b["units"][2]["claim"] = "author: highway removal is mostly a good idea"
        problems = check_brief(b, SOURCE)
        self.assertTrue(any("'Paris'" in p for p in problems))
        self.assertTrue(any("reuses the original's wording" in p for p in problems))

    def test_bad_indices_are_caught(self) -> None:
        b = brief()
        b["units"][0]["section"] = 3
        b["units"][1]["after"] = [1]
        self.assertEqual(len(check_brief(b, SOURCE)), 2)

    def test_chained_dependencies_are_flagged_and_cleared(self) -> None:
        from ghostdraft.paraphrase import unchain
        b = brief()
        b["units"][2]["after"] = [1]  # 2 of 3 units now hang on another: the list order is back
        self.assertTrue(any("`after` links" in p for p in check_brief(b, SOURCE)))
        self.assertEqual(unchain(b), [0])
        self.assertEqual([u["after"] for u in b["units"]], [[], [], []])
        self.assertEqual(check_brief(b, SOURCE), [])

    def test_shuffle_renumbers_and_remaps_dependencies(self) -> None:
        b = brief(sections=[{"heading": "A", "role": "x"}, {"heading": "B", "role": "y"}])
        b["units"] += [{"section": 1, "claim": f"point {k}", "after": []} for k in range(6)]
        s = shuffle(b, seed=7)
        self.assertEqual([u["id"] for u in s["units"]], [f"P{k}" for k in range(1, 10)])
        self.assertEqual([u["section"] for u in s["units"]], [0, 0, 0] + [1] * 6)  # sections keep their order
        seoul = next(u for u in s["units"] if u["claim"] == "Seoul did it")
        first = next(u for u in s["units"] if u["claim"] == "cities demolish motorways")
        self.assertEqual(seoul["after"], [first["id"]])
        self.assertEqual(shuffle(b, seed=7), s)  # deterministic for a seed
        orders = {tuple(u["claim"] for u in shuffle(b, seed=k)["units"]) for k in range(20)}
        self.assertGreater(len(orders), 1)

    def test_render_lists_form_points_and_must_keep(self) -> None:
        md = render_brief(shuffle(brief(), 1), "British spelling.")
        self.assertTrue(md.startswith("Paraphrase brief: Tearing out city motorways"))
        for want in ("British spelling.", "`Inner Loop`", "comes after P", "this list is shuffled"):
            self.assertIn(want, md)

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
        from ghostdraft.prompts import build_paraphrase_prompt
        plain = build_paraphrase_prompt(0.75, 20)
        floored = build_paraphrase_prompt(0.75, 20, min_copy=0.85, extra_budget=10)
        self.assertNotIn("HARD COPY FLOOR", plain)
        self.assertIn("HARD COPY FLOOR: 85%", floored)
        self.assertIn("About 85% of the submission", floored)  # the target is raised to the floor
        self.assertIn("About 75% of the submission", build_paraphrase_prompt(0.75, 20, min_copy=0.6))


if __name__ == "__main__":
    unittest.main()
