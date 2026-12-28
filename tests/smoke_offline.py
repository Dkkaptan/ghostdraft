"""Run `ghostdraft construction` or `ghostdraft paraphrase` end to end with a replayed base model: no Modal, no GPU.

The orchestrator is the real one (your Claude or ChatGPT login, same tools and prompt).
Only `sample` is faked: it hands back continuations saved by an earlier run, in order, whatever
the prompt. Use it to check that prompt and tool changes work before spending GPU time. Its copy
rate and prose mean nothing, because the replayed text does not continue Claude's prompts.

    $PY tests/smoke_offline.py
    $PY tests/smoke_offline.py --replay ~/.ghostdraft/runs/RUN --effort medium
    $PY tests/smoke_offline.py --paraphrase SOURCE.md   # real brief extraction
    $PY tests/smoke_offline.py --paraphrase SOURCE.md --from-brief BRIEF.json

PY is the skill's own Python: ~/.ghostdraft/venv/bin/python. It needs one earlier run to replay.
Output goes to a temporary folder (printed at the end), not to runs/, so `ghostdraft runs` stays clean.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import tempfile
from pathlib import Path

# Before anything reads ~/.ghostdraft/.env: whatever breaks below, no request can reach the paid GPU.
os.environ.update(GHOSTDRAFT_BASE_URL="http://127.0.0.1:9", GHOSTDRAFT_API_KEY="offline")

from ghostdraft import base, cli, common, loop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", help="run folder whose samples to replay (default: newest run with samples)")
    ap.add_argument("--task", default="In about 80 words, explain to a board why a warehouse should be automated in stages.")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--budget", type=int, default=2)
    ap.add_argument("--min-copy", type=cli._minimum, help="a minimum share, to see how the planner deals with it")
    ap.add_argument("--temperature", type=float, help="fix the temperature (the replayed text ignores it)")
    ap.add_argument("--model")
    ap.add_argument("--backend", choices=["claude", "codex"])
    ap.add_argument("--paraphrase", metavar="SOURCE", help="smoke-test `ghostdraft paraphrase` on this source file")
    ap.add_argument("--from-brief", help="with --paraphrase: reuse a saved brief instead of extracting one")
    ap.add_argument("--keep-headings", action="store_true", help="with --paraphrase: keep the source's headings")
    ap.add_argument("-o", "--out", help="also save the final text to this file")
    a = ap.parse_args()

    runs = sorted(d for d in common.RUNS.glob("*/") if (d / "samples").is_dir())
    replay = Path(a.replay) if a.replay else (runs[-1] if runs else None)
    pool = sorted((replay / "samples").glob("gen_*.txt"))[1:] if replay else []  # gen_0001 is that run's task
    if not pool:
        raise SystemExit("No saved samples to replay. Pass --replay RUN_DIR.")
    texts = itertools.cycle([p.read_text(encoding="utf-8") for p in pool])

    class ReplayLM:
        key, limit, ignored = "", None, False

        def __init__(self, run: str | None = None) -> None:
            self.calls = 0

        async def warm(self) -> float:
            return 0.0

        async def complete(self, prompt: str, n: int, temperature: float, max_tokens: int, *_penalties) -> list[str]:
            self.calls += 1
            return [next(texts) for _ in range(n)]

    base.BaseLM = ReplayLM
    common.RUNS = Path(tempfile.mkdtemp(prefix="ghostdraft-smoke-"))
    common.log(f"replaying {len(pool)} samples from {replay}; output in {common.RUNS}")
    if a.paraphrase:
        from ghostdraft.paraphrase import paraphrase
        args = argparse.Namespace(source=a.paraphrase, instructions="", instructions_file=None, length=None,
                                  copy=loop.COPY, min_copy=a.min_copy, budget=a.budget, effort=a.effort, model=a.model,
                                  extract_model=None, backend=a.backend, seed=1,
                                  temperature=a.temperature, top_p=base.TOP_P, min_p=base.MIN_P,
                                  repetition_penalty=None, frequency_penalty=None, keep_headings=a.keep_headings,
                                  brief_only=False,
                                  from_brief=a.from_brief, show=False, verbose=True,
                                  out=a.out)
        asyncio.run(paraphrase(args))
        return
    args = argparse.Namespace(task=a.task, file=None, context=None, brief=False, copy=loop.COPY, min_copy=a.min_copy, budget=a.budget,
                              effort=a.effort, model=a.model, backend=a.backend, show=False, verbose=True,
                              temperature=a.temperature, top_p=base.TOP_P, min_p=base.MIN_P,
                              repetition_penalty=None, frequency_penalty=None, out=a.out)
    asyncio.run(cli.construction(args))


if __name__ == "__main__":
    main()
