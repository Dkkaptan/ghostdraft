"""ghostdraft command line: output files and run folders. No GPU, network or model calls.

    uv run python -m unittest discover tests
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ghostdraft import cli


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
                cli.out_path(str(bad))
        self.assertIsNone(cli.out_path(None))

    def test_saves_once_and_never_overwrites(self) -> None:
        p = cli.out_path(str(self.dir / "çıktı.md"))
        with mock.patch.object(cli, "log"):
            cli.save_out(p, "İlk metin.\n")
            cli.save_out(p, "second")  # appeared meanwhile: warn, keep the file
        self.assertEqual(p.read_text(encoding="utf-8"), "İlk metin.\n")


class RunDirs(Base):
    def test_runs_started_in_the_same_second_get_their_own_folder(self) -> None:
        with mock.patch.object(cli, "RUNS", self.dir / "new" / "runs"), mock.patch.object(cli, "datetime") as dt:
            dt.now.return_value.strftime.return_value = "20261220-120000"
            names = [cli.new_run_dir("task").name for _ in range(3)]
        self.assertEqual(names, ["20261220-120000", "20261220-120000-2", "20261220-120000-3"])


if __name__ == "__main__":
    unittest.main()
