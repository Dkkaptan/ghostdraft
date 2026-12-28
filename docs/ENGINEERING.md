# Engineering notes

What to know before changing Ghostdraft: how the base model behaves, why the design is as it is, how output
quality is measured, and what is still open. Numbers come from development runs in November and December 2026.
Most rest on a handful of runs, so treat them as starting points and not as benchmarks.

## Where the engineering happens

Here. This repo is the source of the engine, its tests, the server and the docs. The separate engine repo from before V1 is
retired. `ghostdraft/.build.json` only stops its old build from overwriting this one: don't update it.

| Part | Where |
|---|---|
| The run: tools, planner, delivery of the text, its settings | `ghostdraft/loop.py` |
| The base-model client and its retries | `ghostdraft/base.py` |
| Every prompt | `ghostdraft/prompts.py` (the tools' descriptions are in `loop.py`) |
| Borrowed wording and the copy rate | `ghostdraft/splice.py` |
| Commands and options; what commands share | `ghostdraft/cli.py`, `ghostdraft/common.py` |
| Paraphrase: the request behind the source, the comparison afterwards | `ghostdraft/paraphrase.py`, `ghostdraft/textsim.py` |
| Running the planner on Codex | `ghostdraft/codex.py` |
| Run reports: records, their reading, the pages | `ghostdraft/runlog.py`, `runview.py`, `report.py`, `trajectory.py`, `mdfmt.py` |
| Runs from before the reports existed | `ghostdraft/legacy.py` |
| Personal codes on the user's side | `ghostdraft/account.py` |
| The GPU server and its tokenizer; codes and credits on the server's side | `server/`, `server/gateway/` |
| The installer | `install.sh` |
| Hosting one's own server, kept out of the README so that customers' agents don't follow it | `docs/SELF_HOSTING.md` |

## Rules that must hold

1. **The loop never judges the text.** No score, floor, check or reminder sends the planner back to improve it. Every such rule
   made the text worse in use, and the `grade` command, whose judge gave one text 79, 70 and 59, was removed in 1.2. A new idea should take a rule away, or do its work in code where the planner doesn't see it.
   The one exception is `--min-copy`, off by default: a number the user sets, counted exactly, and never an opinion on the text.
   1.2.0 had removed it. In the runs before 1.2 all 3 submitted without a minimum missed their target (by 5, 17 and 27 points), and all 7 with one
   met it without a single refusal. The user accepts that facts may go. The prompt mentions it only when it is set.
   With a minimum, a check also lists the words that count as the planner's. Without that list it looked for them sentence by sentence.
   A run with a minimum may draw 60 times instead of 40, so that it can look for better wording before it gives up a fact.
   One replayed run each, at 80%: 82 checks, 93 turns and 7 minutes without the list, 6 checks, 16 turns and 5 minutes with it.
2. **Only verbatim wording is credited.** What counts as borrowed is byte for byte in a saved sample. The rest of a quote counts
   as the planner's, and the text itself is never altered.
3. **One definition of the copy rate**, in `splice.py`, with a version number that each run saves. Change the definition and
   `RATE_VERSION` together. Old runs keep the rate they were saved with.
4. **Old runs stay readable**, with offset tags and with V1's batches of prompts.
5. **The planner stays isolated.** No user settings, no other MCP servers, no shell. It can read only the run folder.
6. **Code never trims the text.** Deleting sentences by script leaves connectors pointing at nothing.
7. **The paraphrase source stays in memory** until the run ends. In the run folder, the planner could read it.
8. **No modes per format.** A script, a speech or a letter is asked for in the task or in `-i`.
9. **Paraphrase is a construction run**, with the same prompt and settings.
10. **A text is the base model's or it is no product.** If the base model never answered, the run fails.
11. **The gateway counts pieces, not draws.** Each run sends a random id in `X-Ghostdraft-Run`. The first call takes a credit,
    which covers `CALLS_PER_CREDIT` (60) calls. That is `BUDGET_MINIMUM` in `loop.py`, the most a run draws by itself, retries included.
    The credit follows what the text needs, never the other way round.
12. **The gateway runs in one container**, because the ledger is one SQLite file. The counting has no `await` inside, so two
    requests cannot spend the same credit.

## The settings, and what supports them

| Setting | Support |
|---|---|
| 90% base-model wording (`COPY`) | arXiv 2609.31876, Pangram 4's average AI score: 0.506 at 60%, 0.398 at 75%, 0.245 at 90%. Quality 0.845, 0.853, 0.831. OLMo-2-32B, almost only English |
| Quotes that the planner retypes, instead of offsets | Same paper, at 90%: 0.226 against 0.245, equal quality, a quarter cheaper |
| 8 samples a draw | A given point turns up in about one sample in four: 90% of draws have it, against 68% with 4 |
| 200 tokens a draw | It drifts after 150 to 200 |
| `top_p` 0.95 | Same paper: raw OLMo-2-7B scored 0.267, and 0.380 at 1.0 |
| Penalties off | RAID (arXiv 2405.07940) found that a repetition penalty of 1.2 lowers detection, with older models. It also hits the facts in the prompt, and its effect on our text is **not measured** |
| The short prompt, Opus 5.6 | Experience with the earlier loop. **Not measured** |

Every setting, with its range and where it is set: [PARAMETERS.md](PARAMETERS.md).

The last five rest on little, and none was measured with TildeOpen. Each change of December 2026 is a commit of its own, so that a
test can undo one at a time.

**How facts get in decides how much can be borrowed.** Calculated for a 200-word product text with 8 facts, if all other wording is
usable: about 51% when the planner types whole sentences around the facts, 81% when it types the phrase, 88% when it only
changes the value in a sentence of the base model, and 98% when the base model writes the value too. Hence the spec sheet above
the page, and tags in which a word may be changed.

## Why a paraphrase starts from a short request

The first step works out what somebody would have typed to get this piece. The writer sees that request and nothing else.

- **It must stay short.** V2 passed on every point, and the planner rebuilt the source from it, in the source's order (0.89, where 1
  is identical). On 27 December 2026 a request without a word limit was tried on five sources. It came out as long as the source or
  longer and read like an outline, while the present prompt gave a request every time. So the limit stays: 30% of the source's
  words, between 90 and 600. The model is told 75% of that, because it overshoots any number.
- **The price is facts.** In that test 99 of 146 facts made it into the request. A text whose facts must all survive is a
  construction from a list of facts.
- **It must not hand over the author's best lines.** A script flags shared runs of 6 words, and asks once more.
- **A fact keeps its outcome and its caveat** ("most kept it", "firms volunteered"). Without them the writer guesses.
- **The comparison comes after the text is final** and goes to the user. Until 1.1 it could refuse a submission twice, and the planner
  then patched in its own words.

## How TildeOpen-30B behaves

- **It holds a paragraph, not a section.** After about 150 to 200 tokens it drifts. Asked for a six-point section
  from notes, it covered about half. Draw 120 to 200 tokens, keep what works, and continue from there.
- **It follows documents, not instructions.** Give it a page on which the passage would naturally appear, with the
  notes at the top and the accepted text below.
- **Expect to discard most draws.** A given point turned up in roughly one draw in four, so ask for 4 to 8 candidates.
- **Separate draws per point don't assemble.** An early version drew each point on its own. The planner ended up
  with fragments and wrote 61% of the text itself to join them.
- **It repeats its prompt.** One recorded copy rate of 76% was really 61%. A stretch of 6 or more words counts as the planner's.
- **It invents.** Look for extra names, figures, quotations from real people, and speaker labels such as `NARRATOR:`.
- **A spoken script needs a seed.** With an empty transcript it wanders off topic or into multi-speaker documentaries.
  With the first sentence or two written for it, it continues well.
- **Temperature:** 1.0 or higher. Lower values make it repetitive.

It was chosen for fluent Turkish alongside English at a size that fits one 80 GB GPU. Its paper describes no
machine-written or instruction data, but Turkish was only about 1.8% of the training data and nobody tested it on people. How
detectors score its raw text is unknown: that is the first thing to measure. OLMo-2-32B is English-only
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
- **Deploying again** keeps the key and the address: `deploy.py` takes the key from `~/.ghostdraft/gateway.env`, else from
  `.env`, never uses a personal code as the key, and stops if it finds none it can trust. On a second computer, copy those files
  over first.
- **Spending** is capped by `max_containers=1` and a 5-minute idle shutdown. Each wake-up costs the start plus those
  idle minutes, so run batches back to back.

## Agent SDK details

- When a session is resumed, turns are reported per query but cost is cumulative. Add up the turns and take the
  last cost.
- Claude Code deletes old transcripts, so each run copies its own to `data/transcript.jsonl`.

## Testing without the GPU

```bash
UV_PROJECT_ENVIRONMENT=~/.ghostdraft/venv uv run python -m unittest discover tests   # no model calls
~/.ghostdraft/venv/bin/python tests/smoke_offline.py                                 # real planner, replayed samples
```

The smoke test shows whether a prompt or tool change works from start to finish. It uses a little of your plan. Its
prose and copy rate mean nothing, because the replayed samples don't continue the planner's prompts.

## Open work

1. **Score raw TildeOpen text** on Pangram and Originality. If it is flagged, no prompt can help and the base model has to change.
   Read their terms first.
2. **Compare 1.1 with this version** on the same few tasks: the detectors, whether the task was followed, whether the facts
   survived. If the text got worse, undo the commits for the prompt, the 90%, the draw size and the planner one at a time.
3. **Sentences that are wholly the planner's.** Pangram 4 labels sentences and merges short runs, so single words of the planner
   inside a borrowed sentence probably disappear, and a row of its own sentences does not. Reports show the longest stretch.
4. **A better base model**, if one appears that is strong in Turkish and trained without machine-written text.
