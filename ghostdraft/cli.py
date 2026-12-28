"""ghostdraft: a planner model assembles the text; a base language model supplies most of the wording.

Typical use: `ghostdraft warm` once, then `ghostdraft construction "task" -o out.md` or `ghostdraft paraphrase source.md -o out.md`.
Each run is also saved to runs/<timestamp>/: start at its README.md. runs/README.md lists them all.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from . import account, codex, common, loop, report
from .base import FREQUENCY, MIN_P, REPETITION, TOP_P, BaseLM, BaseLMError
from .common import log
from .prompts import build_system_prompt
from .splice import save_sample


async def construction(args: argparse.Namespace) -> None:
    out = common.out_path(args.out)
    task = Path(args.file).read_text(encoding="utf-8") if args.file else args.task
    if not (task or "").strip():
        sys.exit("Give a task as an argument or with -f FILE.")
    documents = [(Path(p).name, Path(p).read_text(encoding="utf-8")) for p in args.context or []]
    args.model = common.resolve_model(args.model, args.backend)
    args.budget = loop.draws(args.budget, args.min_copy)
    common.subscription_login(args.model)
    common.load_tokenizer()
    account.require_credit()
    run_dir = common.new_run_dir(task)
    context_files = []
    for gid, (name, text) in enumerate(documents, start=2):
        save_sample(run_dir / "samples", gid, text)
        context_files.append((gid, name))
    await loop.orchestrate(loop.Job(
        run_dir=run_dir, task=task, system_prompt=build_system_prompt(args.copy, args.budget, context_files, args.min_copy),
        context_files=context_files, out=out, **loop_settings(args)))


def loop_settings(args: argparse.Namespace) -> dict:
    """The options of `add_loop_args`, as fields of a Job."""
    return {k: getattr(args, k) for k in ("model", "effort", "budget", "copy", "min_copy", "temperature", "top_p", "min_p",
                                          "repetition_penalty", "frequency_penalty", "verbose", "show")}


def warm(_args: argparse.Namespace) -> None:
    async def go():
        log("waking the base model (cold start takes a few minutes)...")
        log(f"ready in {await BaseLM().warm():.0f}s")
    asyncio.run(go())


def base(args: argparse.Namespace) -> None:
    async def go():
        lm = BaseLM()
        lm.top_p, lm.min_p = args.top_p, args.min_p
        texts = await lm.complete(args.prompt, args.n, args.temperature, args.max_tokens,
                                  REPETITION if args.repetition_penalty is None else args.repetition_penalty,
                                  FREQUENCY if args.frequency_penalty is None else args.frequency_penalty)
        if lm.ignored:
            log("this server doesn't know the penalties yet, so it drew without them")
        for i, t in enumerate(texts):
            print(f"\x1b[2m--- sample {i + 1} ---\x1b[0m\n{args.prompt}\x1b[1m{t}\x1b[0m\n")
    asyncio.run(go())


def runs(args: argparse.Namespace) -> None:
    """One line per saved run, oldest first, to compare variants side by side."""
    cols = [("run", 15), ("tags", 6), ("turns", 5), ("sec", 4), ("copy", 5), ("tok", 4),
            ("smp", 3), ("loc", 3), ("chk", 3), ("task", 0)]
    if not common.RUNS.is_dir():
        return log(f"no runs yet in {common.RUNS}")
    print("  ".join(f"{c:<{w}}" if w else c for c, w in cols))
    dirs = [d for d in sorted(common.RUNS.iterdir()) if d.is_dir() and report.load_meta(d)]
    for d in dirs[-args.last:]:
        m = report.load_meta(d)
        tf = next((p for p in (d / "task.md", d / "task.txt") if p.exists()), None)
        task = tf.read_text(encoding="utf-8").split("\n")[0] if tf else ""
        cells = [d.name, m.get("tags", "offset"), m.get("turns"), m.get("seconds"),
                 f"{m['copy_rate']:.0%}" if m.get("copy_rate") is not None else None, m.get("tokens"),
                 m.get("sample_calls"), m.get("locate_calls"), m.get("check_calls"), task[:50]]
        print("  ".join(f"{'-' if v is None else v!s:<{w}}" if w else str(v) for v, (_, w) in zip(cells, cols)))
    print("\nsmp/loc/chk = sample/locate/check_copy_rate calls ('-' = not recorded by that version)")
    print(f"details: {common.RUNS / 'README.md'}")


def report_cmd(args: argparse.Namespace) -> None:
    """Rebuild the markdown of saved runs; runs from before the reports existed are upgraded first."""
    if not common.RUNS.is_dir():
        return log(f"no runs yet in {common.RUNS}")
    dirs = [Path(p).resolve() for p in args.run] or sorted(d for d in common.RUNS.iterdir() if (d / "samples").is_dir())
    archive = common.HOME / "archive" / "legacy-run-files"
    for d in dirs:
        try:
            if any((d / f).exists() for f in report.LEGACY_FILES):
                notes = report.upgrade_legacy(d, archive)
                log(f"{d.name}: upgraded" + (f" ({'; '.join(notes)})" if notes else ""))
            else:
                report.import_transcript(d)
                report.render_run(d)
                log(f"{d.name}: rebuilt", dim=True)
        except Exception as e:  # noqa: BLE001 - one broken run must not stop the rest
            log(f"{d.name}: FAILED ({type(e).__name__}: {e})")
    report.render_index(common.RUNS)
    log(f"index: {common.RUNS / 'README.md'}")


def _share(v: str) -> float:
    x = float(v)
    if not 0 <= x <= 1:
        raise argparse.ArgumentTypeError("give a number from 0 to 1")
    return x


def _minimum(v: str) -> float:
    """--min-copy accepts 0.8, 80 and 80%."""
    x = float(v.strip().rstrip("%"))
    x = x / 100 if x > 1 else x
    if not 0 < x < 1:
        raise argparse.ArgumentTypeError("give a percentage such as 80, or a share such as 0.8")
    return x


def _temperature(v: str) -> float:
    x = float(v)
    if not 0.1 <= x <= 2:
        raise argparse.ArgumentTypeError("give a number from 0.1 to 2")
    return x


def _repetition(v: str) -> float:
    x = float(v)
    if not 1 <= x <= 2:
        raise argparse.ArgumentTypeError("give a number from 1 (off) to 2")
    return x


def _frequency(v: str) -> float:
    x = float(v)
    if not 0 <= x <= 2:
        raise argparse.ArgumentTypeError("give a number from 0 (off) to 2")
    return x


def add_sampling_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--top-p", type=_share, default=TOP_P,
                   help=f"draw from the likeliest words that add up to this probability (default {TOP_P}; 1 = all words)")
    p.add_argument("--min-p", type=_share, default=MIN_P,
                   help="drop words less likely than this share of the likeliest one, e.g. 0.02 "
                        "(default 0 = off; useful with --top-p 1)")
    p.add_argument("--repetition-penalty", type=_repetition, metavar="X",
                   help="make words less likely that are already in the prompt or the draw, 1 (off) to 2, e.g. 1.05. It also "
                        "hits names and figures from the prompt (default: off, but the planner may use it; 1 forbids that)")
    p.add_argument("--frequency-penalty", type=_frequency, metavar="X",
                   help="make a word less likely each time the draw has used it, 0 (off) to 2, e.g. 0.2. The prompt doesn't "
                        "count (default: off, but the planner may use it; 0 forbids that)")


def add_loop_args(p: argparse.ArgumentParser) -> None:
    """Options of the loop, the same for every command that runs it."""
    p.add_argument("--copy", type=_share, default=loop.COPY,
                   help=f"target share of the wording from the base model (default {loop.COPY})")
    p.add_argument("--min-copy", type=_minimum, metavar="SHARE",
                   help="hard minimum for that share, e.g. 80: a text below it is not accepted. The planner may leave out facts "
                        "to reach it, so use it only when the share matters more than completeness (default: none)")
    p.add_argument("--budget", type=int,
                   help=f"most draws from the base model (default {loop.BUDGET}, or {loop.BUDGET_MINIMUM} with --min-copy)")
    p.add_argument("--effort", default=loop.EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--model", help=f"the planner (default {common.DEFAULT_MODEL}, or {codex.DEFAULT_MODEL} on codex)")
    p.add_argument("--backend", choices=["claude", "codex"],
                   help="what plans the piece: your Claude login, or your ChatGPT login through Codex "
                        "(default: codex when started from inside Codex, else claude)")
    p.add_argument("-t", "--temperature", type=_temperature,
                   help="fix the base model's temperature for every draw, 0.1 to 2; below 1 it tends to repeat itself "
                        "(default: the planner chooses, usually about 1.05)")
    add_sampling_args(p)
    p.add_argument("--show", action="store_true", help="colour the output by source")
    p.add_argument("-v", "--verbose", action="store_true", help="print the planner's notes")


def main() -> None:
    ap = argparse.ArgumentParser(prog="ghostdraft", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("warm", help="wake the GPU").set_defaults(fn=warm)
    account.add_parser(sub)

    b = sub.add_parser("base", help="raw base-model continuation")
    b.add_argument("prompt")
    b.add_argument("-n", type=int, default=2)
    b.add_argument("-t", "--temperature", type=_temperature, default=1.05)
    b.add_argument("-m", "--max-tokens", type=int, default=200)
    add_sampling_args(b)
    b.set_defaults(fn=base)

    # `write` is this command's name in V1 and still works
    c = sub.add_parser("construction", aliases=["write"], help="construct a new piece from a task")
    c.add_argument("task", nargs="?", help="the writing task (or use -f)")
    c.add_argument("-f", "--file", help="read the task from a file")
    c.add_argument("-o", "--out", help="also save the final text to this file (never overwrites)")
    c.add_argument("-c", "--context", nargs="*", help="documents the answer may quote from")
    c.add_argument("--brief", action="store_true", help=argparse.SUPPRESS)  # what it did is now always so
    add_loop_args(c)
    c.set_defaults(fn=lambda a: asyncio.run(construction(a)))

    from .paraphrase import add_parser as add_paraphrase
    add_paraphrase(sub)

    r = sub.add_parser("runs", help="compare saved runs")
    r.add_argument("--last", type=int, default=20, help="show the most recent N runs (default 20)")
    r.set_defaults(fn=runs)

    rp = sub.add_parser("report", help="rebuild the markdown reports of saved runs")
    rp.add_argument("run", nargs="*", help="run folders (default: every run in runs/)")
    rp.set_defaults(fn=report_cmd)

    args = ap.parse_args()
    try:
        args.fn(args)
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit("stopped")
    except (BaseLMError, common.ModelError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
