# Engineering notes

What to know before changing Ghostdraft: how the base model behaves, why the design is as it is, how output
quality is measured, and what is still open. Numbers come from development runs in November and December 2026.
Most rest on a handful of runs, so treat them as starting points and not as benchmarks.

## Where the engineering happens

Here. This repo is the source of the engine, its tests, the server and the docs. Up to V1 (tag `v1`) most of `ghostdraft/`
was generated from a separate engine repo. That repo is retired: don't build from it into this one, because it lacks
everything since V1. `ghostdraft/.build.json` stays only to protect against that. It holds the hashes of the V1 files, and
the old build stops when they don't match. Don't update it.

| Part | Where |
|---|---|
| Command line, base-model client, the construction loop | `ghostdraft/cli.py` |
| Paraphrase: the request behind the source, the check at `submit` | `ghostdraft/paraphrase.py` |
| Every prompt except the grader's | `ghostdraft/prompts.py` |
| Borrowed spans, the copy rate, where the planner's own words sit | `ghostdraft/splice.py` |
| Comparing a text with its source | `ghostdraft/textsim.py` |
| Running the planner on Codex | `ghostdraft/codex.py` |
| Run reports | `ghostdraft/report.py` |
| Grading | `ghostdraft/grade.py`, `ghostdraft/grade_prompts.py` |
| Personal codes on the user's side: `connect`, `credits`, the check before a run | `ghostdraft/account.py` |
| The GPU server and its tokenizer | `server/` |
| Personal codes on the server's side: who may draw, credits, the owner's commands | `server/gateway/` |
| The installer | `install.sh` |
| Instructions for people who host their own server, kept out of the README so that customers' agents don't follow them | `docs/SELF_HOSTING.md` |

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
7. **No modes per format.** A script, a speech or a letter is asked for in the task or in `-i`. A built-in format
   guide would compete with the user's own.
8. **Paraphrase is a construction run.** It takes `COPY`, `BUDGET`, `EFFORT` and `TAGS` from `cli.py`, and its prompt is
   the one of `construction --brief`, byte for byte (a test checks this; only `--min-copy` adds to it). Improve a
   paraphrase in the step that writes the request, or improve the loop for both modes.

9. **The gateway counts pieces, not draws.** Each run sends a random id in `X-Ghostdraft-Run`. The first call takes a credit,
   and 40 calls are covered (`CALLS_PER_CREDIT`: the default budget of 30 plus the extension of 10). Raise it if either grows.
   A changed client can reuse an id, but it gains nothing: the 40 calls are the limit.
10. **The gateway runs in one container**, because the ledger is one SQLite file. The counting has no `await` inside, so two
    requests cannot spend the same credit.

## Why paraphrase was rebuilt after V1

In use, V1 paraphrases read as more machine-made than construction runs did. The cause was not measured. Reading the code
suggested this:

- **Too much was fixed.** Every claim, example and qualifier had to survive, in the source's sections. A given point
  turns up in about one draw in four, so the planner patched in the rest in its own words.
- **The base model was handed the notes**, which an assistant model wrote, and it imitates what it is handed.
- **It ran on other settings** than construction: effort, budget, tags and draw length.

V2 moved paraphrase onto the construction loop, but its first step still took the source apart: core points with limits,
optional material, must-keep items. In the first real run (one run, one short text) the result kept the source's order
(0.89) and reached 66% base-model wording. Measured afterwards on that 239-word source, the task had 355 words, so it was an
outline of the whole piece, and the prompt added about 545 words of rules that construction doesn't have.

Now the first step is instruction backtranslation: what would somebody have typed to get this piece? The construction
loop gets the answer and nothing else. No GPU run has tested it yet.

- **The request is capped** at 30% of the source's words, between 90 and 300. The model is told 75% of the cap, because it
  overshoots any number. The same source now gives a request of about 75 words, and a task of about 100.
- **It must not hand over the author's best lines.** Early versions passed on "mostly worth pursuing, but not a free
  lunch", which is the source's key sentence.
- **A fact keeps its outcome and its caveat** ("most kept it", "firms volunteered"). Without them the writer has to
  guess or invent.
- **The planner isn't told that there is a source.** It hears of the check only when something needs repair.
- **The trade-off:** a detail outside the request is lost, and the check doesn't report it.
- **The check is limited to two reports**, because the judge is noisy. On a text with four planted errors it found all
  four, twice, and it passed a clean one. It first flagged harmless images as inventions, which made the planner replace
  base-model wording with its own, so the prompt now allows them.
- **The copy rate hides where the planner's words sit.** Runs now also record the planner's longest unbroken stretch and
  its largest share of one paragraph.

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
- **A spoken script needs a seed.** With an empty transcript it wanders off topic or into multi-speaker documentaries.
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

Score = 100 × meaning × fluency. The formula is at the top of `grade.py`. Why it is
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

1. **Run the backtranslated paraphrase on the GPU** and compare it with V1 and V2 on the same sources, on `grade` and on
   how the text reads. So far it has only run with replayed samples, which say nothing about prose.
2. **Repair the joins.** Add a pass that reads only the sentences on either side of each join (`joins_of` finds them)
   and fixes references and transitions.
3. **Compare offset and quote tags.** Run the same tasks both ways. Move construction to quote tags only if they save
   time without hurting the prose. This needs GPU time.
4. **Make the grader steadier.** Take the majority label over three judge calls, and measure the spread again.
5. **Grade `construction` runs.** The grader needs a source text. For `construction`, the task's facts and requirements could take
   its place.
6. **Test the sampling cut-off.** `top_p` 0.95 removes the least likely 5% of the probability at every word. Compare it
   with `--top-p 1 --min-p 0.02` on raw `base` samples first, then on whole runs.
