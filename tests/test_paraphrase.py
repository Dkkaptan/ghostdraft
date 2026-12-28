"""ghostdraft paraphrase: text checks, the brief, the task made from it, the comparison after the run. No GPU or network.

    uv run python -m unittest discover tests
"""

import argparse
import asyncio
import json
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

from ghostdraft import common, loop, paraphrase as P, report, textsim
from ghostdraft.paraphrase import (
    REQUEST_MAX, REQUEST_MIN, arrange, check_brief, extract, paraphrase_checks, parse_brief, quotations, render_task,
    request_limit, request_words,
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

    def test_the_requesters_instructions_win(self) -> None:
        self.assertNotIn("they win", render_task(arrange(brief(), 1)))
        md = render_task(arrange(brief(), 1), "Make it a YouTube script.")
        self.assertLess(md.index("they win"), md.index("## Requester's instructions"))
        self.assertTrue(md.rstrip().endswith("Make it a YouTube script."))

    def test_paraphrase_checks(self) -> None:
        c = paraphrase_checks(REWRITE, SOURCE, ["Seoul", "Inner Loop", "“Traffic adapts”"])
        self.assertEqual(c["must_keep_missing"], [])
        self.assertGreaterEqual(c["plan"]["one_to_one"], 0.8)


class Turkish(unittest.TestCase):
    def test_capital_i_and_decomposed_letters(self) -> None:
        self.assertEqual(textsim.words("İstanbul'da İklim"), ["istanbul'da", "iklim"])
        s = "Şehir merkezindeki yolların kaldırılması iyi bir fikirdir."
        self.assertEqual(textsim.words(unicodedata.normalize("NFD", s)), textsim.words(s))

    def test_numbers_may_change_their_separators(self) -> None:
        source = "Belediye 12.500 ağaç dikti, bütçenin %3,5'ini harcadı."
        self.assertEqual(check_brief(brief(facts=["12,500 trees", "3.5% of the budget"]), source), [])
        self.assertTrue(check_brief(brief(facts=["13,500 trees"]), source))

    def test_a_closing_curly_quote_ends_a_sentence(self) -> None:
        self.assertEqual(len(textsim.sentences("He said “we will wait for it.” Then they all went home again.")), 2)

    def test_a_protected_word_is_not_masked_inside_others(self) -> None:
        self.assertEqual(textsim.longest_shared_run("nobody knew what we know", "nobody knew what we know", ["no"])[0], 5)


def submitted(draft: str) -> str:
    """events.jsonl of a run whose planner submitted `draft`."""
    return "\n".join(json.dumps(e) for e in (
        {"t": 0, "type": "prompt", "text": "task"},
        {"t": 1, "type": "tool_use", "id": "a", "name": "mcp__ghostdraft__submit", "input": {"draft": draft}},
        {"t": 2, "type": "tool_result", "id": "a", "content": "Submitted (0.0% copied)."}))


class Run(unittest.TestCase):
    """The whole command, with the loop and the model calls replaced."""

    def go(self, *replies, source: str = SOURCE, saved: dict | None = None) -> tuple[list, list]:
        tmp = Path(tempfile.mkdtemp())
        (tmp / "s.md").write_text(source, encoding="utf-8")
        (tmp / "b.json").write_text(json.dumps(brief() if saved is None else saved), encoding="utf-8")
        a = argparse.Namespace(
            source=str(tmp / "s.md"), out=None, instructions=None, instructions_file=None, length=None, copy=0.75, min_copy=None, budget=40,
            effort="low", model=None, backend="claude", temperature=None, top_p=0.95, min_p=0.0, repetition_penalty=None,
            frequency_penalty=None, show=False,
            verbose=False, extract_model=None, brief_only=False, from_brief=str(tmp / "b.json"), keep_headings=False, seed=1)
        jobs, logs, left = [], [], list(replies)

        async def run(job) -> str:
            data = job.run_dir / report.DATA
            self.assertEqual(list(data.iterdir()), [])  # nothing about the source is there while the planner works
            jobs.append(job)
            meta = {"submitted": True, "api_equivalent_cost_usd": 1.0, **job.meta}
            job.on_finish(meta, None)
            (data / "meta.json").write_text(json.dumps(meta))
            (data / "events.jsonl").write_text(submitted("The new text."))
            return "The new text."

        async def ask(model, system, prompt):
            r = left.pop(0)
            if isinstance(r, Exception):
                raise r
            return r, 0.01

        with mock.patch.object(loop, "orchestrate", run), mock.patch.multiple(
                common, RUNS=tmp / "runs", subscription_login=lambda m: None,
                                 log=lambda m, dim=False: logs.append(m)), \
                mock.patch.object(P.account, "require_credit", lambda: None), mock.patch.object(P, "_ask", ask):
            asyncio.run(P.paraphrase(a))
        return jobs, logs

    def test_the_comparison_reaches_the_user_and_never_the_planner(self) -> None:
        from ghostdraft.prompts import build_system_prompt
        jobs, logs = self.go("- added: no such thing")
        self.assertEqual(jobs[0].system_prompt, build_system_prompt(0.75, 40))
        self.assertNotIn("araphrase", jobs[0].task)
        meta = report.load_meta(jobs[0].run_dir)
        self.assertEqual((meta["check"], meta["total_cost_usd"]), ("- added: no such thing", 1.01))
        self.assertIn("no such thing", logs[-1])
        self.assertIn("no such thing", (jobs[0].run_dir / "README.md").read_text())

    def test_a_failed_comparison_is_said(self) -> None:
        self.assertIn("NOT compared", self.go(RuntimeError("limit"))[1][-1])

    def test_a_runs_own_brief_works_and_an_empty_one_starts_nothing(self) -> None:
        self.assertTrue(self.go("none", saved={"brief": brief(), "extract": {}})[0][0].task.startswith("Write an English"))
        for over in ({"saved": {"facts": ["a"]}}, {"source": " \n"}):
            with self.assertRaises(SystemExit):
                self.go(**over)

    def test_a_usable_first_answer_survives_a_broken_retry(self) -> None:
        replies = [json.dumps(brief(facts=["Seoul, 2003"])), "Sorry, here it is."]

        async def ask(model, system, prompt):
            return replies.pop(0), 0.0
        with mock.patch.object(P, "_ask", ask), mock.patch.object(common, "log", lambda *a, **k: None):
            b, record = asyncio.run(extract(SOURCE, "", "claude-x"))
        self.assertEqual((b["facts"], record["attempts"]), (["Seoul, 2003"], 2))

    def test_a_run_from_an_older_version_still_renders(self) -> None:
        d = Path(tempfile.mkdtemp()) / "20261224-101500"
        (d / "data").mkdir(parents=True)
        (d / "samples").mkdir()
        (d / "task.md").write_text("Old task")
        (d / "samples" / "gen_0001.txt").write_text("Old task")
        (d / "data" / "events.jsonl").write_text(submitted("Seoul did it."))
        (d / "data" / "source.md").write_text(SOURCE)
        (d / "data" / "brief.json").write_text(json.dumps({"brief": {"must_keep": ["The case"]}, "extract": {}}))
        (d / "data" / "meta.json").write_text(json.dumps({
            "mode": "paraphrase", "brief": True, "request_words": 70, "facts": 3, "shuffle_seed": 7, "min_copy": 0.8,
            "min_copy_met": True, "floor_refusals": 2, "extra_budget": 10,
            "reviews": [{"problems": [{"type": "invented", "quote": "x", "note": "an old finding"}], "cost_usd": 0}]}))
        report.render_run(d)
        md = (d / "README.md").read_text()
        for want in ("an old finding", "seed 7", "3 facts", "copy floor", "The case"):
            self.assertIn(want, md)


if __name__ == "__main__":
    unittest.main()
