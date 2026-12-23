# Engineering notes

What to know before changing Ghostdraft: how the base model behaves, why the design is as it is, how output
quality is measured, and what is still open. Numbers come from development runs in November and December 2026.
Most rest on a handful of runs, so treat them as starting points and not as benchmarks.

## Who owns which file

| Files | Maintained |
|---|---|
| `ghostdraft/*.py` except the two below, and `tests/test_cli.py`, `test_codex.py`, `test_paraphrase.py`, `test_splice.py` | Generated from a separate engine repo. `ghostdraft/.build.json` holds their hashes, and the build stops if one was edited here |
| `ghostdraft/grade.py`, `ghostdraft/grade_prompts.py`, `tests/test_grade.py`, `tests/smoke_offline.py` | Here, by hand. `cli.py` and `report.py` pick up `grade` when it is present (`optional("grade")`) |
| `SKILL.md`, `README.md`, `docs/`, `scripts/`, `server/` | Here, by hand |

## Rules that must hold

1. **Verbatim or nothing.** Every borrowed character comes byte for byte from a saved sample. No fuzzy matching and
   no whitespace clean-up. A lenient match would credit the planner's wording to the base model, and the
   attribution in the reports would be wrong.
2. **One definition of the copy rate.** `_copy_rate` in `splice.py` counts `o200k_base` tokens. A stretch that
   repeats 6+ consecutive words of the prompt that produced it counts as the planner's. Change this and old runs
   can no longer be compared with new ones.
3. **Both tag forms keep working** (`<copy gen= c0= c1=/>` and `<copy gen=N>text</copy>`), so old drafts can still
   be rebuilt.
4. **The planner stays isolated.** No user settings, no other MCP servers, no shell. It can read only the run folder.
5. **Code never trims the text.** If a run misses a hard limit, it is reported as failed. Deleting sentences by
   script leaves connectors pointing at nothing.
6. **The paraphrase source stays in memory** until the run ends. In the run folder, the planner could read it.

## How TildeOpen-30B behaves

- **It holds a paragraph, not a section.** After about 150 to 200 tokens it drifts. Asked for a six-point section
  from notes, it covered about half. Draw 120 to 200 tokens, keep what works, and continue from there.
- **It follows documents, not instructions.** Give it a page on which the passage would naturally appear, with the
  notes at the top and the accepted text below.
- **Expect to discard most draws.** A given point turned up in roughly one draw in four, so ask for 4 to 8 candidates.
- **Separate draws per point don't assemble.** An early version drew each point on its own. The planner ended up
  with fragments and wrote 61% of the text itself to join them.
- **It repeats its prompt.** One recorded copy rate of 76% was really 61% once echoes were counted properly.
- **It invents.** Look for extra names, figures, quotations from real people, and speaker labels such as `NARRATOR:`.
- **Narration needs a seed.** With an empty transcript it wanders off topic or into multi-speaker documentaries.
  With the first sentence or two written for it, it continues well.
- **Temperature:** 1.0 or higher. Lower values make it repetitive.

It was chosen for fluent Turkish alongside English at a size that fits one 80 GB GPU. OLMo-2-32B is English-only
and is the fallback for English work. OLMo-3-32B was weak in Turkish.

## Server and tokenizer

- **The stock fast tokenizer is broken.** The transformers converter turns sentencepiece's literal-space symbols
  into added tokens, which puts a space token between words. `add_prefix_space` in the stock config forces that
  conversion on every load. vLLM uses the fast tokenizer and has no slow mode, so the model reads and writes garbage.
- **The fix** is in `server/tokenizer/`. `tokenizer_class: PreTrainedTokenizerFast` makes transformers 5 load the
  JSON as it is. `build_tokenizer.py` rebuilds it and compares it with the slow tokenizer.
- **After changing the vLLM or transformers version**, run the check. It uses only a CPU and must print `TOKENIZER OK`:
  `uvx modal run server/modal_app.py::tokcheck`
- **Known, harmless difference:** a prompt that starts with whitespace loses the leading `▁` token.
- **Deploying again** keeps the key in `~/.ghostdraft/.env`. On a second computer, copy that file over first.
  Without it, `deploy.py` creates a new key and the first computer is locked out.
- **Spending** is capped by `max_containers=1` and a 5-minute idle shutdown. Each wake-up costs the start plus those
  idle minutes, so run batches back to back.

## Agent SDK details

- When a session is resumed, turns are reported per query but cost is cumulative. Add up the turns and take the
  last cost.
- Claude Code deletes old transcripts, so each run copies its own to `data/transcript.jsonl`.
- **Planner turns are the bottleneck.** In one early run, 35 of 56 turns were single `locate` calls. `locate` now
  takes every span at once, and quote tags need no lookup at all. The trade-off is that quote tags resend the
  borrowed text with every check, which costs output tokens.

## Measuring quality

```bash
"$G" grade RUN          # one model call, no GPU; adds a score card to the run's README
"$G" grade --all        # grades new runs, only rescores the rest
"$G" grade RUN --redo   # ask the judge again
```

Score = 100 × meaning × fluency, and × opening for narration. The formula is at the top of `grade.py`. Why it is
built this way:

- **The judge labels, code scores.** The judge returns verdicts with exact quotes, never a number. A label whose
  quote isn't in the text is dropped.
- **Axes multiply**, so good fluency cannot make up for lost meaning. Meaning is squared because the claims are the
  contract.
- **Small and large inventions are separate labels.** With a single "new claim" label, harmless colour was punished
  like a made-up fact.
- **The judge is noisy.** One 160-word run scored 79, 70 and 59 on three separate calls. On a short text, a single
  label moves the score several points. Read the quoted labels first, and compare versions only on averages over
  several runs or calls.

Findings from the first nine graded paraphrases:

- No core claim was lost or contradicted. Meaning lost points to weakened claims and small invented ones, 4 to 5 of
  the latter per run.
- Most fluency faults sit where two spans meet. In one run it was 6 of 6.

## Testing without the GPU

```bash
UV_PROJECT_ENVIRONMENT=~/.ghostdraft/venv uv run python -m unittest discover tests   # no model calls
~/.ghostdraft/venv/bin/python tests/smoke_offline.py                                 # real planner, replayed samples
```

The smoke test shows whether a prompt or tool change works from start to finish. It uses a little of your plan. Its
prose and copy rate mean nothing, because the replayed samples don't continue the planner's prompts.

## Open work

1. **Check meaning before `submit`.** Grading happens after the run. Checking the draft against the brief inside the
   loop, and returning invented or weakened claims to the planner, would fix them while samples are still available.
2. **Repair the joins.** Add a pass that reads only the sentences on either side of each join (`joins_of` finds them)
   and fixes references and transitions.
3. **Compare offset and quote tags.** Run the same tasks both ways. Keep quote tags for `write` only if they save
   time without hurting the prose. This needs GPU time.
4. **Make the grader steadier.** Take the majority label over three judge calls, and measure the spread again.
5. **Grade `write` runs.** The grader needs a source text. For `write`, the task's facts and requirements could take
   its place.
