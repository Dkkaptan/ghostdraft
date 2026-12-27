"""What every command shares: where things live, messages to the user, output files, and who plans the piece."""

from __future__ import annotations

import contextlib
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from . import codex, report
from .splice import encoding, save_sample

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("GHOSTDRAFT_HOME") or ROOT).expanduser()  # where .env and runs/ live
ENV_FILE = HOME / ".env"
RUNS = HOME / "runs"
DEFAULT_MODEL = "claude-opus-5-6"

load_dotenv(ENV_FILE)


class ModelError(Exception):
    """A call to Claude or Codex failed: its own message, for the user."""


def log(msg: str, dim: bool = False) -> None:
    with contextlib.suppress(OSError, UnicodeError):  # a message nobody can read must not end the run
        print(f"\x1b[2m{msg}\x1b[0m" if dim else msg, file=sys.stderr, flush=True)


def new_run_dir(task: str) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    stamp, k = datetime.now().strftime("%Y%m%d-%H%M%S"), 1
    while True:  # two runs may start in the same second: the second one gets a -2
        run_dir = RUNS / (stamp if k == 1 else f"{stamp}-{k}")
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            k += 1
    (run_dir / "samples").mkdir()
    (run_dir / report.DATA).mkdir()
    (run_dir / "task.md").write_text(task, encoding="utf-8")
    save_sample(run_dir / "samples", 1, task)
    return run_dir


def out_path(out: str | None) -> Path | None:
    """Check -o before anything is spent: the folder must exist, and nothing is ever overwritten."""
    if not out:
        return None
    p = Path(out).expanduser().resolve()
    if p.exists():
        sys.exit(f"-o: {p} already exists. Choose another name.")
    if not p.parent.is_dir():
        sys.exit(f"-o: the folder {p.parent} does not exist.")
    return p


def save_out(out: Path | None, text: str) -> None:
    if out is None:
        return
    try:
        with out.open("x", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")
        log(f"saved: {out}")
    except OSError as e:  # the text is on stdout and in the run folder as well
        log(f"warning: could not save to {out}: {e}")


def resolve_model(model: str | None, backend: str | None, claude_default: str = DEFAULT_MODEL) -> str:
    """The planner's model. It also decides what runs it: Claude, or Codex on a ChatGPT login.
    Without --model or --backend, a run started from inside Codex uses Codex."""
    backend = backend or os.environ.get("GHOSTDRAFT_BACKEND")
    if not model:
        backend = backend or ("codex" if os.environ.get("CODEX_THREAD_ID") else "claude")
        if backend not in ("claude", "codex"):
            sys.exit(f"GHOSTDRAFT_BACKEND must be claude or codex, not {backend!r}.")
        return codex.DEFAULT_MODEL if backend == "codex" else claude_default
    if backend and (backend == "codex") != codex.handles(model):
        sys.exit(f"--model {model} does not run on the {backend} backend.")
    return model


def subscription_login(model: str) -> None:
    if codex.handles(model):
        try:
            codex.find_codex()
        except RuntimeError as e:
            sys.exit(str(e))
    elif os.environ.pop("ANTHROPIC_API_KEY", None):
        log("note: ANTHROPIC_API_KEY ignored; running on your Claude subscription login.")


def load_tokenizer() -> None:
    """The copy rate needs a file that is downloaded once. Fetch it before anything is spent."""
    try:
        encoding()
    except Exception as e:  # noqa: BLE001 - whatever stands between here and the file
        sys.exit("The tokenizer could not be downloaded, so nothing was started. This happens once per computer and needs "
                 f"openaipublic.blob.core.windows.net; a sandbox may be blocking it. ({type(e).__name__})")
