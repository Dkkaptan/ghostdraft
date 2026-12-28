"""ghostdraft command line: output files and run folders. No GPU, network or model calls.

    uv run python -m unittest discover tests
"""

import asyncio
import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ghostdraft import base, cli, common, loop


class Base(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()


class Out(Base):
    def test_refuses_an_existing_file_and_a_missing_folder(self) -> None:
        (self.dir / "a.md").write_text("mine", encoding="utf-8")
        for bad in (self.dir / "a.md", self.dir / "nope" / "a.md"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                common.out_path(str(bad))
        self.assertIsNone(common.out_path(None))

    def test_saves_once_and_never_overwrites(self) -> None:
        p = common.out_path(str(self.dir / "çıktı.md"))
        with mock.patch.object(common, "log"):
            common.save_out(p, "İlk metin.\n")
            common.save_out(p, "second")  # appeared meanwhile: warn, keep the file
        self.assertEqual(p.read_text(encoding="utf-8"), "İlk metin.\n")


class RunDirs(Base):
    def test_runs_started_in_the_same_second_get_their_own_folder(self) -> None:
        with mock.patch.object(common, "RUNS", self.dir / "new" / "runs"), mock.patch.object(common, "datetime") as dt:
            dt.now.return_value.strftime.return_value = "20261220-120000"
            names = [common.new_run_dir("task").name for _ in range(3)]
        self.assertEqual(names, ["20261220-120000", "20261220-120000-2", "20261220-120000-3"])


class Commands(unittest.TestCase):
    def parsed(self, *argv: str):
        """The options a command would run with, without running it."""
        seen = []
        async def catch(args):
            seen.append(args)
        from ghostdraft import paraphrase
        with mock.patch.object(sys, "argv", ["ghostdraft", *argv]), mock.patch.object(cli, "construction", catch), \
                mock.patch.object(paraphrase, "paraphrase", catch):
            cli.main()
        return seen[0]

    def test_write_is_still_accepted_as_construction(self) -> None:
        self.assertEqual(self.parsed("write", "a task").task, self.parsed("construction", "a task").task)

    def test_paraphrase_runs_with_the_construction_settings(self) -> None:
        a, b = self.parsed("construction", "a task"), self.parsed("paraphrase", "source.md")
        for name in ("budget", "effort", "copy", "min_copy", "temperature", "top_p", "min_p", "repetition_penalty", "frequency_penalty"):
            self.assertEqual(getattr(a, name), getattr(b, name), name)

    def test_temperature_is_the_planners_unless_the_user_sets_it(self) -> None:
        self.assertIsNone(self.parsed("construction", "a task").temperature)
        self.assertEqual(self.parsed("paraphrase", "source.md", "--temperature", "1.2").temperature, 1.2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parsed("construction", "a task", "--temperature", "0")

    def test_a_minimum_share_can_be_a_percentage_and_is_off_by_default(self) -> None:
        self.assertIsNone(self.parsed("construction", "a task").min_copy)
        for given, share in (("0.8", 0.8), ("80", 0.8), ("80%", 0.8), ("65", 0.65)):
            self.assertEqual(self.parsed("paraphrase", "source.md", "--min-copy", given).min_copy, share)
        for bad in ("0", "1", "100", "-5"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parsed("construction", "a task", "--min-copy", bad)

    def test_a_run_with_a_minimum_may_draw_more(self) -> None:
        from server.gateway.ledger import CALLS_PER_CREDIT
        self.assertEqual((loop.draws(None, None), loop.draws(None, 0.8)), (loop.BUDGET, loop.BUDGET_MINIMUM))
        self.assertEqual((loop.draws(5, None), loop.draws(5, 0.8)), (5, 5))  # the user's own number holds
        self.assertGreaterEqual(CALLS_PER_CREDIT, max(loop.BUDGET, loop.BUDGET_MINIMUM))  # no run is cut off half-way for a credit

    def test_top_p_must_be_a_share(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parsed("construction", "a task", "--top-p", "95")


class Sampling(unittest.TestCase):
    def body(self, **settings) -> dict:
        with mock.patch.dict(os.environ, GHOSTDRAFT_BASE_URL="http://x", GHOSTDRAFT_API_KEY="k"):
            lm = base.BaseLM()
        for k, v in settings.items():
            setattr(lm, k, v)
        reply = mock.Mock(status_code=200, json=lambda: {"choices": [{"text": "t"}]})
        with mock.patch.object(lm.http, "post", mock.AsyncMock(return_value=reply)) as post:
            asyncio.run(lm.complete("p", 1, 1.0, 16))
        return post.call_args.kwargs["json"]

    def test_min_p_is_sent_only_when_set(self) -> None:
        self.assertEqual(self.body()["top_p"], base.TOP_P)
        self.assertNotIn("min_p", self.body())
        sent = self.body(top_p=1.0, min_p=0.02)
        self.assertEqual((sent["top_p"], sent["min_p"]), (1.0, 0.02))

    def draw(self, answer: dict, **penalties) -> tuple[dict, bool]:
        with mock.patch.dict(os.environ, GHOSTDRAFT_BASE_URL="http://x", GHOSTDRAFT_API_KEY="k"):
            lm = base.BaseLM()
        reply = mock.Mock(status_code=200, json=lambda: {"choices": [{"text": "t"}], **answer})
        with mock.patch.object(lm.http, "post", mock.AsyncMock(return_value=reply)) as post:
            asyncio.run(lm.complete("p", 1, 1.0, 16, **penalties))
        return post.call_args.kwargs["json"], lm.ignored

    def test_penalties_are_sent_only_when_on(self) -> None:
        sent, ignored = self.draw({})
        self.assertFalse(ignored or {"repetition_penalty", "frequency_penalty"} & set(sent))
        sent, _ = self.draw({}, repetition=1.05, frequency=0.2)
        self.assertEqual((sent["repetition_penalty"], sent["frequency_penalty"]), (1.05, 0.2))

    def test_a_server_that_drops_a_penalty_is_noticed(self) -> None:
        for answer, ignored in (({}, True),                                         # a gateway from before the penalties
                                ({"settings": {"repetition_penalty": 1.05}}, False),  # one that passed it on
                                ({"object": "text_completion"}, False)):              # vLLM itself
            self.assertEqual(self.draw(answer, repetition=1.05)[1], ignored, answer)

    def test_penalties_have_a_range_and_are_unset_by_default(self) -> None:
        parsed = Commands.parsed
        a = parsed(self, "construction", "a task")
        self.assertEqual((a.repetition_penalty, a.frequency_penalty), (None, None))
        a = parsed(self, "paraphrase", "s.md", "--repetition-penalty", "1.1", "--frequency-penalty", "0")
        self.assertEqual((a.repetition_penalty, a.frequency_penalty), (1.1, 0.0))
        for bad in (("--repetition-penalty", "0.9"), ("--frequency-penalty", "-1")):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parsed(self, "construction", "a task", *bad)


if __name__ == "__main__":
    unittest.main()
