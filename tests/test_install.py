"""install.sh in a made-up home folder, with this working copy as the download. No GPU, model or Modal calls."""

import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def uv(*args: str) -> str:
    return subprocess.run(["uv", *args], capture_output=True, text=True, check=True).stdout.strip()


@unittest.skipUnless(shutil.which("uv"), "needs uv")
class Install(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name) / "home folder"  # with a space, as some have
        self.home.mkdir()
        self.tar = Path(tmp.name) / "skill.tar.gz"
        files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=REPO, capture_output=True, text=True,
                               check=True).stdout.splitlines()
        with tarfile.open(self.tar, "w:gz") as t:
            for f in files:
                if (REPO / f).is_file() and not f.startswith("server/tokenizer"):
                    t.add(REPO / f, f"ghostdraft-main/{f}")
        # the made-up home would otherwise download Python and every package again
        self.env = {"PATH": os.environ["PATH"], "HOME": str(self.home), "GHOSTDRAFT_SOURCE": self.tar.as_uri(),
                    "UV_CACHE_DIR": uv("cache", "dir"), "UV_PYTHON_INSTALL_DIR": uv("python", "dir")}

    def install(self, *args: str, **env: str) -> subprocess.CompletedProcess:
        return subprocess.run(["sh", "-s", "--", *args], input=(REPO / "install.sh").read_text(encoding="utf-8"), text=True,
                              capture_output=True, env={**self.env, **env}, cwd=self.home)

    def test_install_update_and_failures(self) -> None:
        skill, link = self.home / ".agents/skills/ghostdraft", self.home / ".claude/skills/ghostdraft"
        r = self.install()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ready", r.stdout)
        self.assertTrue((link / "SKILL.md").samefile(skill / "SKILL.md"))

        (skill / "my-note.txt").write_text("mine")
        self.assertEqual(self.install().returncode, 0)
        kept = list((self.home / ".ghostdraft/archive").glob("skill-*/my-note.txt"))
        self.assertEqual(len(kept), 1)  # moved, not deleted
        self.assertFalse((skill / "my-note.txt").exists())

        before = (skill / "SKILL.md").stat().st_mtime_ns
        self.assertNotEqual(self.install(GHOSTDRAFT_SOURCE="file:///nothing.tar.gz").returncode, 0)
        self.assertEqual((skill / "SKILL.md").stat().st_mtime_ns, before)  # a failed download changes nothing
        self.assertEqual(list((self.home / ".agents/skills").glob(".ghostdraft-new*")), [])
        self.assertNotEqual(self.install("https://only-an-address").returncode, 0)
        r = self.install("https://x.invalid", "gd_x_1")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a complete access code", r.stderr)
        self.assertNotIn("ready", r.stdout)

    def test_a_working_checkout_is_left_alone(self) -> None:
        skill, link = self.home / ".agents/skills/ghostdraft", self.home / ".claude/skills/ghostdraft"
        for d in (skill, link):
            shutil.copytree(REPO, d, ignore=shutil.ignore_patterns(".git", "runs", ".venv", "tokenizer", "__pycache__"))
        (skill / ".git").mkdir()
        (link / "mine.txt").write_text("mine")
        r = self.install()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Kept your git checkout", r.stdout)
        self.assertIn("another copy", r.stdout)
        self.assertTrue((link / "mine.txt").exists())


if __name__ == "__main__":
    unittest.main()
