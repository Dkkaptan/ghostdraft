# Parameters

Every setting in Ghostdraft: what it does, its default, its range, and who can change it. Why the main defaults are what they are:
[ENGINEERING.md](ENGINEERING.md#the-settings-and-what-supports-them).

You can ask your agent for any option in plain words ("temperature 1.1", "at least 80% base model"). "Planner" means that the
planner may choose the value for each draw. Once you set such a value yourself, it holds for the whole run and the planner can't change it.

## How the base model picks words

For `construction`, `paraphrase` and `base` (raw samples).

| Option | Default | You can set | Planner | What it does |
|---|---|---|---|---|
| `--temperature`, `-t` | planner's choice, 1.05 if it names none | 0.1 to 2 | 0.7 to 1.5 | Higher gives less predictable wording. Below 1 it repeats itself; too high and it stops making sense |
| `--top-p` | 0.95 | 0 to 1 | no | Draws only from the likeliest words that add up to this probability. 1 allows all words |
| `--min-p` | 0 (off) | 0 to 1 | no | Drops words less likely than this share of the likeliest one. Useful with `--top-p 1`, for example 0.02 |
| `--repetition-penalty` | off (1) | 1 to 2 | 1 to 1.3 | Makes everything already in the **prompt or the draw** less likely, names and figures included. 1.05 is mild |
| `--frequency-penalty` | off (0) | 0 to 2 | 0 to 1 | Makes a word less likely each time **the draw** has used it. The prompt doesn't count. 0.2 is mild |

- **To forbid a penalty,** set it to its off value (`--repetition-penalty 1`, `--frequency-penalty 0`). Without that, the planner may use it.
- **Penalties need a server of version 1.3 or later.** An older gateway draws without them; the run then says so, and its record holds
  `penalties_ignored`.
- **These settings act together.** A high temperature with a penalty and `--top-p 1` breaks sentences sooner than any of them alone.

## How much is drawn

| Setting | Default | You can set | Planner | What it does |
|---|---|---|---|---|
| `--budget` | 40 draws, or 60 with `--min-copy` | any number | no | Most draws in a run. With a minimum, the planner has more to choose from before it gives up a fact |
| Samples per draw | 8 | only in `base`: `-n` | 1 to 8 | How many versions of a passage the planner can choose from |
| Tokens per draw | 200 | only in `base`: `-m` | 16 to 700 | Length of a draw. The base model drifts after 150 to 200 |
| The text it continues | – | only in `base` | writes it | The base model imitates it, in style as well as in subject |

## How much of the text is the base model's

| Option | Default | You can set | What it does |
|---|---|---|---|
| `--copy` | 0.9 | 0 to 1 | The **target** share. Runs often end below it |
| `--min-copy` | none | 0.8, 80 or 80% | A **hard minimum**: a text below it is not accepted. It raises the target if that is lower |

`--min-copy` is not recommended for most pieces. The planner may leave out facts to reach it, and a run can end without a text (the
last draft is kept in `not-submitted.md`). With a minimum of 80%, a run took two to three times as long and about twice the plan usage
of runs without one, and ended just above it (80.4%). That is one run on replayed samples, not on the live base model. Documents given with `-c` count as borrowed; the task never does.

## The planner

| Option | Default | You can set | What it does |
|---|---|---|---|
| `--model` | `claude-opus-5-6`, or `gpt-6-astra` on Codex | any model of your login | Plans, chooses, checks and assembles |
| `--effort` | `xhigh` | `low` to `max` | How long it thinks |
| `--backend` | Codex if started inside Codex, else Claude | `claude`, `codex` | Whose login it uses |

## What to write

| Option | Mode | Default | What it does |
|---|---|---|---|
| `-f`, or the task itself | construction | – | The writing task |
| `-c` | construction | none | Documents that the text may quote |
| `-i`, `--instructions-file` | paraphrase | none | Your wishes: format, voice, language, banned words |
| `--length` | paraphrase | about the source's | Target length in words |
| `--keep-headings` | paraphrase | off | Keeps the headings and the order of the points |
| `--extract-model` | paraphrase | `claude-sonnet-5-6`, or the planner's model on Codex | Works out the request, and compares the result with the source |
| `--seed` | paraphrase | random, and recorded | Order in which the facts are given. It does **not** make the base model's draws repeatable |
| `--brief-only`, `--from-brief` | paraphrase | off | Stop after the request; start from an edited one |

`-o` (output file), `--show` (colours by source) and `--verbose` don't change the text.

## Fixed in the code

No option changes these.

| Constant | Value | Where | What it does |
|---|---|---|---|
| `MIN_RUN` | 4 words | `ghostdraft/splice.py` | Shortest stretch credited to the base model in a quote that isn't exact |
| `ECHO_RUN` | 6 words | `ghostdraft/splice.py` | A stretch this long that repeats the prompt counts as the planner's |
| `REQUEST_SHARE`, `_MIN`, `_MAX` | 30%, 90, 600 words | `ghostdraft/paraphrase.py` | Length limit of a paraphrase's request, against its source |
| `ASK_SHARE` | 75% | `ghostdraft/paraphrase.py` | The part of that limit the model is told, because it overshoots |
| `HEADING_WORDS` | 15 words | `ghostdraft/paraphrase.py` | Extra room in the request for each kept heading |
| `BRIEF_RUN` | 6 words | `ghostdraft/paraphrase.py` | A request sharing this many words in a row with the source is flagged |
| `max_turns` | 200 | `ghostdraft/loop.py` | Most planner turns, on Claude only |
| `RETRY_AFTER`, `RETRY_UNTIL` | 2 and 8 s, 300 s | `ghostdraft/base.py` | When a failed draw is tried again |

`MIN_RUN` and `ECHO_RUN` define the share itself. Changing one changes what is counted, not how the text reads, and needs a new
`RATE_VERSION`.

## The server

Set by whoever runs it, in `server/modal_app.py` unless stated otherwise. A change needs a new deployment.

| Setting | Value | What it does |
|---|---|---|
| `MODEL_ID` | `TildeAI/TildeOpen-30b` | **The base model**, where most of the wording comes from |
| `--dtype` | `bfloat16` | Full weights, not compressed |
| `MAX_MODEL_LEN` | 8,192 tokens | Prompt and draw together |
| `GPU` | A100, 80 GB (`GHOSTDRAFT_GPU`) | Hardware |
| `max_containers`, `max_inputs` | 1, 16 | One GPU at most, and requests at the same time |
| `scaledown_window` | 5 minutes | Idle time before the GPU sleeps |
| `LIMITS` in `server/gateway/gateway.py` | the ranges above, 8 samples, 700 tokens | What the gateway accepts. **A new sampling setting must be added here**, or it never reaches the GPU |
| `CALLS_PER_CREDIT` in `server/gateway/ledger.py` | 60 draws | What one credit covers |

## Where a run records its settings

`~/.ghostdraft/runs/<time>/README.md` shows them, and `data/meta.json` holds them. `ghostdraft runs` compares runs. For a setting left to
the planner, the value of each draw is in `trajectory.md`.
