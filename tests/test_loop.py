"""The whole run with a scripted planner and a fake base model. No GPU, network or model calls.

The planner is scripted through the Codex path, which takes plain tool objects.
"""

import argparse
import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from ghostdraft import base, cli, codex, common, loop

SAMPLE = "The harbour was quiet that morning and nobody had yet come down to open the shutters."


class Loop(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def go(self, *turns, gpu=lambda k: None, session="s", old_server=False, **over):
        """Each of `turns` plays the planner for one turn. `gpu(k)` may raise at the k-th draw.
        Sets .out, .code, .meta, .run, .said (tool replies) and .logs."""
        self.said, self.logs, left, draws = [], [], list(turns), []
        self.penalties = penalties = []

        class LM:
            key, limit, calls, ignored = "", None, 0, False

            def __init__(self, run=None): pass
            async def warm(self): return 0.0

            async def complete(self, prompt, n, temperature, max_tokens, repetition, frequency):
                draws.append((n, temperature, max_tokens))
                penalties.append((repetition, frequency))
                self.ignored = old_server and (repetition, frequency) != (1.0, 0.0)
                self.calls += 1
                gpu(len(draws))
                return [SAMPLE] * n

        async def planner(*, tools, prompt, **kw):
            by = {t.name: t.handler for t in tools}
            self.offered = {k for t in tools if t.name == "sample" for k in t.input_schema["properties"]}

            async def call(name, **a):
                r = await by[name](a)
                self.said.append(r["content"][0]["text"])
                return r
            await left.pop(0)(call)
            return argparse.Namespace(subtype="success", session_id=session, num_turns=1, total_cost_usd=None, errors=None)

        args = argparse.Namespace(**{**dict(
            task="Say something about a harbour.", file=None, context=None, brief=False, copy=loop.COPY, min_copy=None, budget=3, effort="low",
            model="gpt-test", backend=None, show=False, verbose=False, temperature=None, top_p=0.95, min_p=0.0,
            repetition_penalty=None, frequency_penalty=None,
            out=str(self.dir / "out.md")), **over})
        out, self.code = io.StringIO(), 0
        with mock.patch.object(common, "RUNS", self.dir / "runs"), mock.patch.object(base, "BaseLM", LM), \
                mock.patch.object(loop, "log", lambda m, dim=False: self.logs.append(m)), \
                mock.patch.object(cli.account, "require_credit"), mock.patch.object(codex, "find_codex"), \
                mock.patch.object(codex, "run", planner), contextlib.redirect_stdout(out):
            try:
                asyncio.run(cli.construction(args))
            except SystemExit as e:
                self.code = e.code
        self.out, self.draws = out.getvalue(), draws
        self.run_dir = max((self.dir / "runs").glob("2*"), key=lambda d: d.stat().st_ctime_ns)  # the newest
        self.meta = json.loads((self.run_dir / "data" / "meta.json").read_text(encoding="utf-8"))
        self.saved = (self.dir / "out.md").read_text(encoding="utf-8") if (self.dir / "out.md").exists() else None

    async def good(self, call):
        await call("sample", prompt="Harbour.", n=1)
        await call("submit", draft=f"<copy gen=2>{SAMPLE}</copy>")

    def test_a_borrowed_passage_reaches_the_output_and_the_report(self) -> None:
        self.go(self.good)
        self.assertEqual((self.code, self.out.strip(), self.saved), (0, SAMPLE, SAMPLE + "\n"))
        self.assertEqual([self.meta[k] for k in ("submitted", "copy_rate", "sample_calls", "copy_rate_version")], [True, 1.0, 1, 2])
        self.assertTrue((self.run_dir / "README.md").exists())

    def test_nothing_the_planner_reads_measures_it_against_the_target(self) -> None:
        async def turn(call):
            await call("sample", prompt="p")
            await call("check_copy_rate", draft="All of this is mine.")
            await call("submit")
        self.go(turn)
        self.assertTrue(self.said[1].startswith("copy rate: 0.0% of"))
        for text in self.said:
            self.assertNotRegex(text.lower(), r"target|left|only \d|below|refus")
        self.assertEqual((self.code, self.out.strip()), (0, "All of this is mine."))  # submitted without retyping it
        self.assertTrue(any("none of this text" in m for m in self.logs))

    MIXED = f"This whole opening sentence is mine and mine alone. <copy gen=2>{SAMPLE}</copy>"

    def test_a_text_below_the_users_minimum_is_not_accepted(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1)
            self.assertTrue((await call("submit", draft=self.MIXED)).get("is_error"))
            await call("submit", draft=f"<copy gen=2>{SAMPLE}</copy>")
        self.go(turn, min_copy=0.8)
        self.assertRegex(self.said[1], r"at least 80%\. That is \d+ of \d+ tokens short")
        self.assertIn("counted as yours: This whole opening sentence is mine and mine alone", self.said[1])
        self.assertEqual((self.code, self.out.strip()), (0, SAMPLE))
        self.assertEqual([self.meta[k] for k in ("min_copy", "min_copy_met", "floor_refusals")], [0.8, True, 1])
        self.assertIn("80%: met · submit refused 1×", (self.run_dir / "README.md").read_text(encoding="utf-8"))

    def test_a_check_names_the_planners_own_words_only_when_there_is_a_minimum(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1)
            await call("check_copy_rate", draft=self.MIXED)
            await call("submit", draft=f"<copy gen=2>{SAMPLE}</copy>")
        for floor in (None, 0.8):
            self.go(turn, min_copy=floor)
            self.assertEqual("counted as yours: This whole opening" in self.said[1], floor is not None)
            (self.dir / "out.md").unlink()
            self.dir = self.dir / "next"
            self.dir.mkdir()

    def test_the_minimum_is_inclusive(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1)
            await call("submit", draft=self.MIXED)
        self.go(turn)
        exact = self.meta["tokens"]
        copied = round(self.meta["copy_rate"] * exact)
        for floor, code in ((copied / exact, 0), ((copied + 0.5) / exact, 1)):
            self.dir = self.dir / "next"
            self.dir.mkdir()

            async def nothing(call): pass
            self.go(turn, nothing, min_copy=floor)
            self.assertEqual(bool(self.code), bool(code))
        self.assertIn(f"That is 1 of {exact} tokens short", self.said[1])

    def test_a_minimum_that_is_never_reached_keeps_the_draft_and_says_so(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1)
            await call("submit", draft=self.MIXED)

        async def again(call):
            await call("submit")  # the same draft: still refused
        self.go(turn, again, min_copy=0.8)
        self.assertIn("No text reached your minimum of 80%", self.code)
        self.assertEqual((self.out, self.saved, self.meta["submitted"], self.meta["floor_refusals"]), ("", None, False, 2))
        self.assertIn(SAMPLE, (self.run_dir / "not-submitted.md").read_text(encoding="utf-8"))
        events = (self.run_dir / "data" / "events.jsonl").read_text(encoding="utf-8")
        self.assertIn("At least 80% of its wording", events)

    def test_a_base_model_that_never_answers_gives_no_text(self) -> None:
        def down(k): raise base.BaseLMError("base model HTTP 503: down")

        async def turn(call):
            await call("sample", prompt="p")
            await call("submit", draft="Every word of this is the planner's.")
        self.go(turn, gpu=down)
        self.assertIn("HTTP 503", self.code)
        self.assertEqual((self.out, self.saved, self.meta["submitted"]), ("", None, False))

    def test_a_refused_prompt_is_not_a_dead_server(self) -> None:
        def picky(k):
            if k == 1:
                raise base.PromptRefused("base model HTTP 400: too long")

        async def turn(call):
            await call("sample", prompt="p" * 99)
            await self.good(call)
        self.go(turn, gpu=picky)
        self.assertEqual((self.code, self.out.strip()), (0, SAMPLE))
        self.assertNotIn("End your turn", self.said[0])

    def test_a_text_that_cannot_be_printed_is_still_kept(self) -> None:
        with mock.patch.object(loop, "print", side_effect=BrokenPipeError, create=True):
            self.go(self.good)
        self.assertEqual((self.code, self.saved, self.meta["submitted"]), (0, SAMPLE + "\n", True))

    def test_a_draw_that_fails_later_does_not_end_the_run(self) -> None:
        def flaky(k):
            if k == 2:
                raise base.BaseLMError("gone")

        async def turn(call):
            await call("sample", prompt="p", n=1)
            await call("sample", prompt="p", n=1)
            await call("submit", draft=f"<copy gen=2>{SAMPLE}</copy>")
        self.go(turn, gpu=flaky)
        self.assertEqual((self.code, self.out.strip()), (0, SAMPLE))

    def test_a_text_handed_in_survives_an_error_afterwards(self) -> None:
        async def turn(call):
            await self.good(call)
            raise RuntimeError("usage limit reached")
        self.go(turn)
        self.assertEqual((self.code, self.saved), (0, SAMPLE + "\n"))
        self.assertTrue(any("usage limit" in m for m in self.logs))

    def test_a_forgotten_submission_is_asked_for_once(self) -> None:
        async def forgets(call):
            await call("sample", prompt="p", n=1)
            await call("check_copy_rate", draft=f"<copy gen=2>{SAMPLE}</copy>")

        async def remembers(call):
            await call("submit")
        self.go(forgets, remembers)
        self.assertEqual((self.code, self.out.strip(), self.meta["turns"]), (0, SAMPLE, 2))

        async def nothing(call): pass
        self.dir = self.dir / "second"
        self.dir.mkdir()
        self.go(forgets, nothing)
        self.assertEqual((self.out, self.saved), ("", None))  # it may be a fragment, so it is not passed off as the piece
        self.assertIn("not-submitted.md", self.code)
        self.assertEqual((self.run_dir / "not-submitted.md").read_text(encoding="utf-8").strip(), SAMPLE)

    def test_the_draws_end_at_the_budget_and_odd_arguments_are_put_right(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n="20", temperature="9", max_tokens=5)
            await call("sample", prompt="p", n=None, temperature="warm")
            await call("sample", prompt="p")
            self.assertTrue((await call("sample", prompt="p")).get("is_error"))
            await call("submit", draft=f"<copy gen=2>{SAMPLE}</copy>")
        self.go(turn)
        self.assertEqual(self.draws, [(8, 1.5, 16), (loop.SAMPLES, 1.05, loop.MAX_TOKENS), (loop.SAMPLES, 1.05, loop.MAX_TOKENS)])

    def test_a_run_with_a_minimum_has_its_own_number_of_draws(self) -> None:
        async def turn(call):
            await call("submit", draft="x")
        self.go(turn, budget=None)
        self.assertEqual(self.meta["budget"], loop.BUDGET)
        self.go(turn, turn, budget=None, min_copy=0.8, out=str(self.dir / "b.md"))
        self.assertEqual(self.meta["budget"], loop.BUDGET_MINIMUM)
        self.assertIn(f"{loop.BUDGET_MINIMUM} times", (self.run_dir / "system_prompt.md").read_text(encoding="utf-8"))

    def test_the_users_temperature_is_not_the_planners_to_change(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1, temperature=1.4)
            await call("submit", draft="x")
        self.go(turn, temperature=0.9)
        self.assertEqual(self.draws[0][1], 0.9)

    def test_penalties_are_off_unless_the_planner_or_the_user_sets_them(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1)
            await call("sample", prompt="p", n=1, repetition_penalty=1.05, frequency_penalty="7")
            await call("submit", draft="x")
        self.go(turn)
        self.assertEqual(self.penalties, [(1.0, 0.0), (1.05, 1.0)])
        self.assertTrue({"repetition_penalty", "frequency_penalty"} <= self.offered)
        self.go(turn, repetition_penalty=1.0, frequency_penalty=0.3, out=str(self.dir / "b.md"))  # the user's: not the planner's to change
        self.assertEqual(self.penalties, [(1.0, 0.3), (1.0, 0.3)])
        self.assertFalse({"repetition_penalty", "frequency_penalty"} & self.offered)
        self.assertIn("repetition penalty 1, frequency penalty 0.3", (self.run_dir / "README.md").read_text(encoding="utf-8"))

    def test_a_server_without_penalties_is_reported(self) -> None:
        async def turn(call):
            await call("sample", prompt="p", n=1)
            await call("sample", prompt="p", n=1, repetition_penalty=1.1)
            await call("submit", draft="x")
        self.go(turn, old_server=True)
        self.assertNotIn("drawn without them", self.said[0])
        self.assertIn("drawn without them", self.said[1])
        self.assertTrue(self.meta["penalties_ignored"])

    def test_the_task_is_not_borrowed_wording_and_a_document_is(self) -> None:
        doc = self.dir / "notes.md"
        doc.write_text("The harbour master keeps the only key to the old gate.", encoding="utf-8")

        async def turn(call):
            await call("submit", draft="<copy gen=1>Say something about a harbour.</copy>\n\n"
                                       "<copy gen=2>The harbour master keeps the only key to the old gate.</copy>")
        self.go(turn, context=[str(doc)])
        self.assertTrue(0.5 < self.meta["copy_rate"] < 0.8)
        self.assertTrue(any("your documents" in m for m in self.logs))


class Retries(unittest.TestCase):
    def draw(self, *answers, limit=None):
        """Draw once from a server that gives `answers` in turn. Returns (result or error text, requests sent, calls counted)."""
        left, sent = list(answers), []

        def answer(request):
            sent.append(request)
            a = left.pop(0)
            if isinstance(a, Exception):
                raise a
            return httpx.Response(a, json={"choices": [{"text": "one two thr", "finish_reason": "length"}]} if a == 200 else {})

        async def go():
            with mock.patch.dict(os.environ, GHOSTDRAFT_BASE_URL="http://x", GHOSTDRAFT_API_KEY="k"):
                lm = base.BaseLM("piece")
            lm.http = httpx.AsyncClient(base_url="http://x", transport=httpx.MockTransport(answer))
            lm.limit = limit
            try:
                got = await lm.complete("p", 1, 1.0, 16)
            except base.BaseLMError as e:
                got = str(e)
            return got, len(sent), lm.calls
        with mock.patch.object(base, "RETRY_AFTER", (0, 0)):
            return asyncio.run(go())

    def test_a_busy_server_is_tried_again_and_costs_no_call(self) -> None:
        self.assertEqual(self.draw(503, 502, 200), (["one two"], 3, 1))

    def test_a_dropped_connection_is_tried_again_and_may_have_been_counted(self) -> None:
        self.assertEqual(self.draw(httpx.ReadError("gone"), 200), (["one two"], 2, 2))
        self.assertEqual(self.draw(httpx.ConnectError("no route"), 200), (["one two"], 2, 1))
        self.assertEqual(self.draw(httpx.ReadError("gone"), 200, limit=1)[1:], (1, 1))  # it could take a second credit

    def test_a_refusal_is_final(self) -> None:
        for status, counted in ((400, 0), (401, 1), (402, 0), (500, 1)):
            got, sent, calls = self.draw(status)
            self.assertIn(f"HTTP {status}", got)
            self.assertEqual((sent, calls), (1, counted))

    def test_it_gives_up_after_three_tries(self) -> None:
        self.assertEqual(self.draw(503, 503, 503)[1:], (3, 0))


if __name__ == "__main__":
    unittest.main()
