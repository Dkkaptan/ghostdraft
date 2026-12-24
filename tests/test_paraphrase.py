"""ghostdraft paraphrase: text checks, the brief, the task made from it, the content check. No GPU or network.

    uv run python -m unittest discover tests
"""

import unittest

from ghostdraft import textsim
from ghostdraft.paraphrase import (
    REQUEST_MAX, REQUEST_MIN, arrange, check_brief, paraphrase_checks, parse_brief, parse_review, quotations,
    render_task, request_limit, request_words, review_message,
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
    b = {"instruction": "Write an English newspaper column for city readers. My view: tearing out motorways is usually "
                        "sensible, but campaigners oversell it.",
         "facts": ["Rochester, New York: part of the Inner Loop buried", "Seoul: raised road gone, early 2000s",
                   "a slogan: “Traffic adapts”"],
         "order": "free", "headings": []}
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


class Request(unittest.TestCase):
    def test_parse_tolerates_a_code_fence_and_missing_lists(self) -> None:
        b = parse_brief('```json\n{"instruction": " Write a note. ", "facts": ["a", ""]}\n```')
        self.assertEqual((b["instruction"], b["facts"], b["headings"]), ("Write a note.", ["a"], []))

    def test_older_briefs_are_refused_with_the_reason(self) -> None:
        for old in ('{"sections": [], "units": [], "must_keep": []}', '{"task": "x", "core": [{"claim": "y"}]}'):
            with self.assertRaisesRegex(ValueError, "older version"):
                parse_brief(old)

    def test_clean_request_passes(self) -> None:
        self.assertEqual(check_brief(brief(), SOURCE), [])

    def test_a_request_as_long_as_an_outline_is_caught(self) -> None:
        self.assertTrue(any("at most" in p for p in check_brief(brief(facts=["a bare note"] * 40), SOURCE)))
        self.assertEqual([request_limit("word " * n) for n in (50, 600, 9000)], [REQUEST_MIN, 180, REQUEST_MAX])
        self.assertGreater(request_limit(SOURCE, headings=3), request_limit(SOURCE))

    def test_echoes_and_made_up_items_are_caught(self) -> None:
        problems = check_brief(brief(instruction="Say highway removal is mostly a good idea, but oversold.",
                                     facts=["Seoul, 2003"], headings=["The case"]), SOURCE)
        for want in ("reuses the original's wording", "(2003)", "'The case'"):
            self.assertTrue(any(want in p for p in problems), want)

    def test_a_real_quotation_is_not_an_echo_and_a_made_up_one_is_not_protected(self) -> None:
        long = 'the author: "I am wary of how it is usually sold"'
        self.assertEqual(check_brief(brief(facts=[long]), SOURCE), [])
        self.assertEqual(quotations(brief(facts=[long, '"never said"']), SOURCE), ["I am wary of how it is usually sold"])

    def test_free_facts_are_shuffled_and_a_sequence_is_not(self) -> None:
        facts = [f"fact {k}" for k in range(4)]
        orders = {tuple(arrange(brief(facts=facts), seed=k)["facts"]) for k in range(20)}
        self.assertGreater(len(orders), 1)
        self.assertEqual(arrange(brief(facts=facts), 7), arrange(brief(facts=facts), 7))
        self.assertEqual(arrange(brief(facts=facts, order="sequence"), 7)["facts"], facts)

    def test_headings_are_dropped_unless_kept(self) -> None:
        b = brief(headings=["The case", "The catch"])
        self.assertNotIn("The case", render_task(arrange(b, 1)))
        kept = arrange(b, 1, keep_headings=True)
        self.assertEqual((kept["order"], kept["facts"], kept["must_keep"]), ("sequence", b["facts"], b["headings"]))
        self.assertIn("- The case\n- The catch", render_task(kept))

    def test_the_task_is_the_request_and_little_else(self) -> None:
        b = arrange(brief(), 1)
        md = render_task(b, length=300)
        self.assertTrue(md.startswith("Write an English newspaper column"))
        self.assertIn("oversell it. About 300 words.\n", md)
        for fact in b["facts"]:
            self.assertIn(f"- {fact}\n", md)
        self.assertNotIn("araphrase", md)  # the planner is not told that there is an original
        self.assertLess(len(textsim.words(md)), request_words(b) + 30)

    def test_the_requesters_instructions_win_and_the_grader_finds_them(self) -> None:
        from ghostdraft.grade import _task_instructions
        self.assertNotIn("they win", render_task(arrange(brief(), 1)))
        md = render_task(arrange(brief(), 1), "Make it a YouTube script.")
        self.assertLess(md.index("they win"), md.index("## Requester's instructions"))
        self.assertEqual(_task_instructions(md), "Make it a YouTube script.")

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
    return build_paraphrase_prompt(*a, **kw)


class Prompt(unittest.TestCase):
    def test_it_is_exactly_the_construction_prompt(self) -> None:
        from ghostdraft.prompts import build_system_prompt
        for tags in ("offset", "quote"):
            self.assertEqual(prompt(0.75, 30, tags), build_system_prompt(0.75, 30, [], brief=True, tags=tags))


class Review(unittest.TestCase):
    TEXT = "Paris did it in 1999. I like the idea, “mostly”."

    def problems(self, *entries: dict) -> list[dict]:
        import json
        b = brief()
        return parse_review(json.dumps({"problems": list(entries)}), self.TEXT, SOURCE,
                            "\n".join([b["instruction"], *b["facts"]]))

    def test_only_problems_that_can_be_located_count(self) -> None:
        got = self.problems({"type": "missing", "quote": "campaigners oversell it", "note": "nothing on the sales pitch"},
                            {"type": "missing", "quote": "sunken section", "note": "only the original has it"},
                            {"type": "missing", "quote": None, "note": "no quote"},
                            {"type": "invented", "quote": "Paris did it in 1999", "note": "not there"},
                            {"type": "invented", "quote": "Rome did it", "note": "misquoted"},
                            {"type": "changed", "quote": '"mostly"', "note": "curly quotes are fine"},
                            {"type": "style", "quote": "Paris", "note": "not a type"})
        self.assertEqual([x["type"] for x in got], ["missing", "invented", "changed"])
        self.assertEqual(got[0]["quote"], "campaigners oversell it")

    def test_a_note_never_carries_the_source_to_the_writer(self) -> None:
        got = self.problems({"type": "invented", "quote": "Paris", "note": "it removed an elevated expressway in the early 2000s"})
        self.assertNotIn("expressway", review_message(got, 1, 5))

    def test_message_depends_on_the_sample_calls_left(self) -> None:
        got = self.problems({"type": "invented", "quote": "Paris", "note": "x"})
        self.assertIn("Repair by drawing again", review_message(got, 1, 5))
        self.assertIn("used up", review_message(got, 2, 0))


if __name__ == "__main__":
    unittest.main()
