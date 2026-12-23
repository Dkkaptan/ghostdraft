"""Run `ghostdraft write` or `ghostdraft paraphrase` end to end with a replayed base model: no Modal, no GPU.

The orchestrator is the real one (your Claude or ChatGPT login, same tools and prompt).
Only `sample` is faked: it hands back continuations saved by an earlier run, in order, whatever
the prompt. Use it to check that prompt and tool changes work before spending GPU time. Its copy
rate and prose mean nothing, because the replayed text does not continue Claude's prompts.

    $PY tests/smoke_offline.py                   # offset tags, low effort
    $PY tests/smoke_offline.py --tags quote
    $PY tests/smoke_offline.py --replay ~/.ghostdraft/runs/RUN --effort medium
    $PY tests/smoke_offline.py --paraphrase SOURCE.md   # real brief extraction
    $PY tests/smoke_offline.py --paraphrase SOURCE.md \
        --from-brief BRIEF.json --youtube                   # narration mode

PY is the skill's own Python: ~/.ghostdraft/venv/bin/python. It needs one earlier run to replay.
Output goes to a temporary folder (printed at the end), not to runs/, so `ghostdraft runs` stays clean.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import tempfile
from pathlib import Path

import ghostdraft.cli as cli


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", help="run folder whose samples to replay (default: newest run with samples)")
    ap.add_argument("--task", default="In about 80 words, explain to a board why a warehouse should be automated in stages.")
    ap.add_argument("--tags", choices=["offset", "quote"], help="default: offset for write, quote for paraphrase")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--budget", type=int, default=2)
    ap.add_argument("--model")
    ap.add_argument("--backend", choices=["claude", "codex"])
    ap.add_argument("--paraphrase", metavar="SOURCE", help="smoke-test `ghostdraft paraphrase` on this source file")
    ap.add_argument("--from-brief", help="with --paraphrase: reuse a saved brief instead of extracting one")
    ap.add_argument("--min-copy", type=float, help="with --paraphrase: hard copy floor, e.g. 0.8")
    ap.add_argument("--youtube", action="store_true", help="with --paraphrase: YouTube narration output")
    ap.add_argument("--freedom", default="hook", choices=["hook", "cta", "loose"], help="with --youtube")
    ap.add_argument("-o", "--out", help="also save the final text to this file")
    a = ap.parse_args()

    runs = sorted(d for d in cli.RUNS.glob("*/") if (d / "samples").is_dir())
    replay = Path(a.replay) if a.replay else (runs[-1] if runs else None)
    pool = sorted((replay / "samples").glob("gen_*.txt"))[1:] if replay else []  # gen_0001 is that run's task
    if not pool:
        raise SystemExit("No saved samples to replay. Pass --replay RUN_DIR.")
    texts = itertools.cycle([p.read_text(encoding="utf-8") for p in pool])

    class ReplayLM:
        async def warm(self) -> float:
            return 0.0

        async def complete(self, prompt: str, n: int, temperature: float, max_tokens: int) -> list[str]:
            return [next(texts) for _ in range(n)]

    cli.BaseLM = ReplayLM
    cli.RUNS = Path(tempfile.mkdtemp(prefix="ghostdraft-smoke-"))
    cli.log(f"replaying {len(pool)} samples from {replay}; output in {cli.RUNS}")
    if a.paraphrase:
        from ghostdraft.paraphrase import paraphrase
        args = argparse.Namespace(source=a.paraphrase, instructions="", instructions_file=None, length=None,
                                  copy=None, budget=a.budget, effort=a.effort, model=a.model,
                                  extract_model=None, backend=a.backend, tags=a.tags or "quote", seed=1,
                                  min_copy=a.min_copy, brief_only=False,
                                  from_brief=a.from_brief, show=False, verbose=True,
                                  youtube=a.youtube, freedom=a.freedom, minutes=None, out=a.out)
        asyncio.run(paraphrase(args))
        return
    args = argparse.Namespace(task=a.task, file=None, context=None, brief=False, copy=0.75, budget=a.budget,
                              effort=a.effort, model=a.model, backend=a.backend, show=False, verbose=True,
                              tags=a.tags or "offset", out=a.out)
    asyncio.run(cli.write(args))


if __name__ == "__main__":
    main()
