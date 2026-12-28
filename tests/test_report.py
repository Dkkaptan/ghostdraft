"""Run reports, rendered from made-up saved runs. No GPU, network or model calls."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ghostdraft import report, runlog
from ghostdraft.splice import splice

TASK = "Write about rent caps in our town.\n\nAbout 80 words."
A = "When prices rise faster than wages, people cut back.\nThe government acted late."
B = "Landlords then sell up. Rents climb again and nobody is surprised by it at all."
DRAFT = "<copy gen=2 c0=0 c1=52/> So <copy gen=3>Landlords then sell up.</copy> That is my view."
TEXT = "When prices rise faster than wages, people cut back. So Landlords then sell up. That is my view."


def block(gen: int, text: str) -> str:
    return f"=== gen={gen} ({len(text)} chars) ===\n{text}"


ONE_PROMPT = ({"prompt": "A column on rents.", "n": 2}, f"{block(2, A)}\n\n{block(3, B)}\n\n[29 sample calls left]")
# V1: several prompts in one call. The second one holds six words that sample 3 then repeats.
BATCHED = ({"prompts": ["Notes on rents.", "Rents climb again and nobody is surprised"], "n": 1},
           f"--- prompt 1 ---\n{block(2, A)}\n\n--- prompt 2 ---\n{block(3, B)}\n\n[9 sample calls left]")


def use(t: int, msg: str, id_: str, name: str, inp: dict) -> dict:
    return {"t": t, "type": "tool_use", "msg": msg, "id": id_, "name": f"mcp__ghostdraft__{name}", "input": inp,
            "usage": {"output": 100, "thinking": 40}}


def result(t: int, id_: str, content: str) -> dict:
    return {"t": t, "type": "tool_result", "id": id_, "content": content, "is_error": False}


def events(sample: tuple, submit_reply: str) -> list[dict]:
    inp, out = sample
    return [{"t": 0, "type": "prompt", "text": TASK},
            use(3, "m1", "s", "sample", inp), result(20, "s", out),
            use(22, "m2", "l", "locate", {"spans": [{"gen": 2, "text": "When prices rise"}]}),
            result(23, "l", "1. <copy gen=2 c0=0 c1=16/>  «When prices rise»"),
            use(25, "m3", "c", "check_copy_rate", {"draft": DRAFT}),
            result(26, "c", "copy rate: 71.0% of 22 tokens (target 75%)\n\n--- assembled text ---\n" + TEXT),
            use(33, "m4", "u", "submit", {"draft": DRAFT}), result(34, "u", submit_reply),
            {"t": 35, "type": "result", "subtype": "success", "turns": 4, "cost_usd": 0.5}]


class Runs(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name).resolve() / "runs"
        p = mock.patch.object(runlog, "PROJECTS", self.runs.parent / "projects")
        p.start()
        self.addCleanup(p.stop)

    def make(self, name: str, meta: dict, sample: tuple = ONE_PROMPT,
             submit_reply: str = "Submitted (71.0% copied). You are done.") -> Path:
        d = self.runs / name
        (d / "samples").mkdir(parents=True)
        (d / "data").mkdir()
        for gen, text in ((1, TASK), (2, A), (3, B)):
            (d / "samples" / f"gen_{gen:04d}.txt").write_text(text, encoding="utf-8")
        (d / "task.md").write_text(TASK, encoding="utf-8")
        (d / "data" / "events.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events(sample, submit_reply)), encoding="utf-8")
        (d / "data" / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return d

    def current(self, name: str = "20261227-100000", **meta) -> Path:
        return self.make(name, {"mode": "construction", "model": "m", "effort": "xhigh", "base_model": "a/b",
                                "context_files": [], "copy_target": 0.75, "copy_rate": 0.71, "tokens": 22,
                                "submitted": True, "tags": "offset", "seconds": 75, **meta})

    def read(self, d: Path, name: str) -> str:
        return (d / name).read_text(encoding="utf-8")

    def test_a_current_run(self) -> None:
        d = self.current()
        run = report.render_run(d)
        report.render_index(self.runs)
        self.assertEqual(run.final.text, TEXT)
        for name in ("README.md", "final.md"):
            self.assertIn("% copied", self.read(d, name))
            self.assertIn('title="base model · gen 2', self.read(d, name))
        trajectory = self.read(d, "trajectory.md")
        self.assertIn("[2](samples/gen_0002.txt)", trajectory)
        self.assertIn("[gen 2](samples/gen_0002.txt)", self.read(d, "README.md"))
        for name in ("README.md", "trajectory.md", "final.md"):
            self.assertNotRegex(self.read(d, name), r"samples\.md|draft\.md")
        self.assertEqual([p.name for p in (d / "samples.md", d / "draft.md") if p.exists()], [])
        for part in ("## Timeline", "## Step 1 · sample", "## Step 4 · submit", "**accepted**", "A column on rents."):
            self.assertIn(part, trajectory)
        self.assertIn("71%", self.read(self.runs, "README.md"))

    def test_a_line_separator_inside_a_record_does_not_break_it(self) -> None:
        d = self.current()
        said = "one\u2028two\u2029three"
        usage = {"input_tokens": 1, "output_tokens": 55}
        rows = {"data/events.jsonl": [{"t": 1, "type": "text", "msg": "m9", "text": said, "usage": {"output": 1}}],
                "data/transcript.jsonl": [{"type": "assistant", "message": {"id": "m9", "usage": usage, "content": [
                    {"type": "text", "text": said}]}}]}
        for name, records in rows.items():
            (d / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        report.patch_usage(d)
        self.assertEqual(report.load_events(d), [{"t": 1, "type": "text", "msg": "m9", "text": said,
                                                  "usage": {"input": 1, "output": 55}}])
        self.assertEqual(report.events_from_transcript(d / "data" / "transcript.jsonl")[0]["text"], said)

    def test_a_v1_run_with_several_prompts_in_one_call(self) -> None:
        d = self.make("20261222-100000", {"mode": "paraphrase", "brief": True, "units": 5, "must_keep": 1,
                                          "shuffle_seed": 3, "tags": "quote", "copy_rate": 0.66}, BATCHED,
                      "Submitted (66.0% copied). You are done.")
        (d / "data" / "source.md").write_text("Rent caps push landlords out of the market.", encoding="utf-8")
        (d / "data" / "brief.json").write_text(json.dumps({"brief": {"must_keep": ["Lisbon"]}}), encoding="utf-8")
        run = report.render_run(d)
        self.assertEqual(run.prompt_of, {2: "Notes on rents.", 3: "Rents climb again and nobody is surprised"})
        readme = self.read(d, "README.md")
        for part in ("5 points, 1 must-keep items", "## Paraphrase checks", "Lisbon"):
            self.assertIn(part, readme)
        self.assertIn("2 prompts × n=1", self.read(d, "trajectory.md"))

    def test_an_old_run_keeps_the_copy_rate_it_saved(self) -> None:
        d = self.current(copy_rate=0.123)  # measuring this draft again would give another number
        report.render_run(d)
        for name in ("README.md", "final.md"):
            text = self.read(d, name)
            self.assertIn("**12.3% copied**", text)
            self.assertNotIn(f"{splice(DRAFT, d / 'samples').copy_rate:.1%}", text)
            self.assertNotIn("share of tokens", text)
            self.assertNotIn("By token", text)
        self.assertIn("23 tokens · 71.0% copied</summary>", self.read(d, "trajectory.md"))  # as the check reported it

    def test_a_run_with_copy_rate_version_2(self) -> None:
        d = self.current(copy_rate=0.7, copy_rate_version=2, tags="quote", copy_target=0.75)
        quote = "<copy gen=2>When prices rise faster than wages,</copy> and <copy gen=1>rent caps in our town</copy>."
        rows = [{"t": 0, "type": "prompt", "text": TASK},
                use(3, "m1", "s", "sample", {"prompt": "A column."}), result(20, "s", f"{block(2, A)}\n\n{block(3, B)}"),
                use(25, "m2", "c", "check_copy_rate", {"draft": quote}),
                result(26, "c", "copy rate: 70.0% of 14 tokens\nERROR: <copy gen=9 c0=0 c1=1/>: no such passage\n\n"
                                "--- assembled text ---\n..."),
                use(30, "m3", "e", "submit", {}), result(31, "e", "There is no text yet: pass it as `draft`."),
                use(33, "m4", "u", "submit", {}), result(34, "u", "Submitted (70.0% copied). You are done.")]
        (d / "data" / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        run = report.render_run(d)
        self.assertEqual(run.final.text, "When prices rise faster than wages, and rent caps in our town.")
        self.assertEqual(run.exclude, frozenset({1}))  # the task's own words never count
        readme, trajectory = self.read(d, "README.md"), self.read(d, "trajectory.md")
        for part in ("**70.0% copied** (target 75%)", "share of tokens", "By token", "never counts as copied"):
            self.assertIn(part, readme)
        for part in ("**70.0%** of 14 tok · 1 bad tag |", "**check_copy_rate** → **70.0%** of 14 tokens\n",
                     "Tags that did not resolve", "rejected · There is no text yet", "**accepted** · 70.0% copied"):
            self.assertIn(part, trajectory)
        self.assertNotIn("(target", trajectory)
        self.assertIn("sample · n=8 · T=1.05 · max 200", trajectory)  # this version's defaults, not the old 4 and 300

    def test_a_check_made_after_the_run_is_added_to_it(self) -> None:
        d = self.current("20261227-120000", mode="paraphrase", total_cost_usd=1.0)
        (d / "data" / "source.md").write_text("Rent caps push landlords out.", encoding="utf-8")
        report.add_check(d, "Missing: the second argument.\nAdded: a date.", 0.25)
        meta = json.loads(self.read(d, "data/meta.json"))
        self.assertEqual((meta["total_cost_usd"], meta["review_cost_usd"]), (1.25, 0.25))
        self.assertIn("> Missing: the second argument.\\\n> Added: a date.", self.read(d, "README.md"))
        self.assertIn("$1.25", self.read(self.runs, "README.md"))

    def test_a_draft_that_was_never_submitted_is_linked(self) -> None:
        d = self.make("20261227-130000", {"submitted": False}, submit_reply="Not submitted:\nbad")
        (d / "not-submitted.md").write_text("half a text", encoding="utf-8")
        report.render_run(d)
        self.assertIn("(not-submitted.md)", self.read(d, "README.md"))

    def test_an_unsubmitted_run(self) -> None:
        d = self.make("20261227-110000", {"mode": "construction", "submitted": False, "stop": "error_max_turns"},
                      submit_reply="Not submitted; fix these tags first:\nno sample gen_0009.txt")
        run = report.render_run(d)
        report.render_index(self.runs)
        self.assertIsNone(run.final)
        for name in ("README.md", "trajectory.md", "final.md"):  # the link to it is on every page
            self.assertTrue((d / name).exists(), name)
        self.assertIn("No submitted text", self.read(d, "final.md"))
        self.assertIn("**not submitted**", self.read(d, "README.md"))
        self.assertIn("Stopped: error\\_max\\_turns", self.read(d, "README.md"))
        self.assertIn("**rejected**", self.read(d, "trajectory.md"))
        self.assertIn("not submitted", self.read(self.runs, "README.md"))

    def test_a_pre_report_run_is_upgraded_and_its_files_are_kept(self) -> None:
        d = self.runs / "20261210-100000"
        (d / "samples").mkdir(parents=True)
        (d / "data").mkdir()
        for gen, text in ((1, TASK), (2, A), (3, B)):
            (d / "samples" / f"gen_{gen:04d}.txt").write_text(text, encoding="utf-8")
        (d / "task.txt").write_text(TASK, encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"copy_rate": 0.71}), encoding="utf-8")
        (d / "final.txt").write_text(splice(DRAFT, d / "samples").text, encoding="utf-8")

        def record(role: str, content, **message) -> str:
            return json.dumps({"type": role, "timestamp": "2026-12-10T10:00:00Z",
                               "message": {"content": content, **message}}, ensure_ascii=False) + "\n"
        (d / "data" / "transcript.jsonl").write_text(
            record("user", TASK)
            + record("assistant", [{"type": "tool_use", "id": "a", "name": "mcp__ghostdraft__submit",
                                    "input": {"draft": DRAFT}}], id="m1")
            + record("user", [{"type": "tool_result", "tool_use_id": "a", "content": "Submitted (71.0% copied)."}]),
            encoding="utf-8")
        archive = self.runs.parent / "archive"
        self.assertEqual(report.upgrade_legacy(d, archive), [])
        self.assertEqual(json.loads(self.read(d, "data/meta.json"))["steps"], 1)
        self.assertEqual(self.read(d, "task.md"), TASK)
        self.assertIn("% copied", self.read(d, "final.md"))
        self.assertEqual(sorted(p.name for p in (archive / d.name).iterdir()), ["final.txt", "meta.json", "task.txt"])


class Penalties(unittest.TestCase):
    def test_a_draw_shows_only_the_penalties_that_were_on(self) -> None:
        from ghostdraft.trajectory import _penalties
        run = mock.Mock(meta={})
        self.assertEqual(_penalties(run, {"repetition_penalty": 1}), "")
        self.assertEqual(_penalties(run, {"repetition_penalty": 1.05}), " · repetition penalty 1.05")
        run.meta = {"repetition_penalty": 1.0, "frequency_penalty": 0.3}  # fixed by the user
        self.assertEqual(_penalties(run, {"repetition_penalty": 1.05}), " · frequency penalty 0.3")


if __name__ == "__main__":
    unittest.main()
