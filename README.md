# Ghostdraft

An agent skill for drafting prose with two models. A planner (Claude Opus, or GPT-6-Astra through Codex) plans
the piece and checks it. A base language model, TildeOpen-30B, supplies most of the wording, which is spliced in word for word.

It works in **Claude Code**, **OpenAI Codex** and **Google Antigravity**, and can:
- **construction**: write a new piece from a task
- **paraphrase**: work out the request behind a text, then construct a new piece from it without the writer
  seeing the original

The format is yours to ask for in plain words: an essay, a memo, a speech, a video script.

## What you need

- macOS or Linux. [uv](https://docs.astral.sh/uv/) runs the skill's Python, and the installer adds it if it is missing
- **One of two logins for the planner:**
  - **Codex, with ChatGPT.** Install the [Codex command line](https://developers.openai.com/codex/cli) and run
    `codex login`. A run started from inside Codex uses this. An `OPENAI_API_KEY` is ignored.
  - **Claude Pro or Max.** Install [Claude Code](https://code.claude.com/docs), run `claude` once, and sign in with
    `/login`. Runs started anywhere else use this, including from Claude Code and Antigravity. An
    `ANTHROPIC_API_KEY` is ignored.

  `--backend codex` or `--backend claude` overrides the choice.
- **A base model to draw from**, one of these:
  - **An address and a personal code** from somebody who runs a Ghostdraft server. One credit is one piece.
  - **Your own TildeOpen-30B endpoint.** This repo has a script that deploys one on [Modal](https://modal.com), or
    you can bring your own (see [The endpoint](#the-endpoint)). You pay for the GPU time.

## Install with a code

Paste this into Claude Code or Codex, with the address and code you were given:

```
Please install the Ghostdraft skill for me. The installer is
https://raw.githubusercontent.com/Dkkaptan/ghostdraft/main/install.sh (read it first if you like).
Run it with my address and code:
curl -fsSL https://raw.githubusercontent.com/Dkkaptan/ghostdraft/main/install.sh | sh -s -- ADDRESS CODE
Then tell me how to use it.
```

Restart the app afterwards. [docs/SETUP.md](docs/SETUP.md) goes through it step by step. The same command without `-s -- ADDRESS CODE` updates the skill later.

`ghostdraft credits` shows what is left. A credit covers a piece of up to 40 calls to the base model, which is more than the
default settings use. It is taken at the first call, and given back if the base model never answers.

To give other people access to your own server, see [server/gateway](server/gateway/README.md).

## Install with your own server

**1. Clone the skill.** Codex and Antigravity both read `~/.agents/skills`, so one copy serves both:

```bash
mkdir -p ~/.agents/skills
git clone https://github.com/Dkkaptan/ghostdraft.git ~/.agents/skills/ghostdraft
```

**2. For Claude Code, link that copy** into its own skills folder:

```bash
mkdir -p ~/.claude/skills
ln -s ~/.agents/skills/ghostdraft ~/.claude/skills/ghostdraft
```

If you only use Claude Code, you can clone straight into `~/.claude/skills/ghostdraft` instead and adjust the
paths below.

**3. Set up the endpoint.** To deploy it on your own Modal account:

```bash
uvx modal setup
uv run --script ~/.agents/skills/ghostdraft/server/deploy.py
```

This downloads about 62 GB of weights into your Modal storage, installs the corrected tokenizer, deploys the server
and saves its address and key to `~/.ghostdraft/.env`. It runs on one A100 80 GB GPU, which sleeps after 5 idle
minutes, so you pay for the GPU only while it is awake.

If you already have an endpoint, save its address and key yourself:

```bash
mkdir -p ~/.ghostdraft
cat > ~/.ghostdraft/.env <<'EOT'
GHOSTDRAFT_BASE_URL=https://your-endpoint
GHOSTDRAFT_API_KEY=your-key
EOT
chmod 600 ~/.ghostdraft/.env
```

Give the address without `/v1` at the end.

**4. Check it.** The first call downloads the Python packages. `warm` waits for the GPU, and `base` draws a sample,
which should read as fluent text:

```bash
G=~/.agents/skills/ghostdraft/scripts/ghostdraft
"$G" --help
"$G" warm
"$G" base "The harbour was quiet that morning"
```

If the skill doesn't show up in your agent, restart it.

## Use

| Agent | Start it with | See your skills |
|---|---|---|
| Claude Code | `/ghostdraft …` | `/skills` |
| Codex (CLI and IDE extension) | `$ghostdraft …` | `/skills` |
| Antigravity (app and CLI) | `/ghostdraft …` | `/skills` in the CLI |

What follows the name is the same everywhere. For example, in Claude Code or Antigravity:

```
/ghostdraft construction a 300-word note to the board on warehouse automation
/ghostdraft paraphrase notes/essay.md
/ghostdraft paraphrase notes/kodak.md as a YouTube script, about 900 words
```

In Codex:

```
$ghostdraft paraphrase notes/essay.md
```

The finished text is saved in the folder you called it from. A run takes about 5 to 10 minutes, plus the time your
GPU needs to start.

### What you can ask for

Say it in plain words. Your agent turns it into the right settings.

| You want | For example |
|---|---|
| **Construction**: a new piece from a task or notes | "write a memo to the board on warehouse automation" |
| **Paraphrase**: a text with the same content and a fresh structure | "paraphrase essay.md" |
| **Grade**: a paraphrase scored 0 to 100 on meaning and fluency | "grade my last paraphrase" |
| **Raw base-model text**, without a planner | "continue this opening with the base model" |
| **Wake the GPU** before a run | "warm up ghostdraft" |
| **Credits** left on a personal code | "how many ghostdraft credits do I have?" |
| **Past runs**: compare them or rebuild their reports | "compare my last five runs" |

And you can set:

| Setting | Works in | For example |
|---|---|---|
| Format: essay, memo, speech, video script | construction, paraphrase | "as a YouTube script" |
| Length | construction, paraphrase | "about 600 words" |
| Language, voice, reader, spelling, banned words | construction, paraphrase | "British spelling, first person, for investors" |
| Target share of base-model wording | construction, paraphrase | "aim for 80% base model" |
| Minimum share of base-model wording | paraphrase | "at least 75% base model, no exceptions" |
| Temperature | construction, paraphrase, raw text | "temperature 1.2" |
| Top p and min p | construction, paraphrase, raw text | "top p 1, min p 0.02" |
| Number of draws from the base model | construction, paraphrase | "allow up to 40 draws" |
| Planner and its effort | construction, paraphrase | "use Codex", "maximum effort" |
| Documents it may quote | construction | "use report.md as a source" |
| Notes as the task | construction | "these are notes, don't count their wording" |
| The original's structure | paraphrase | "keep my headings and order" |
| The plan before the writing | paraphrase | "show me the request first" |
| The model that reads and checks the source | paraphrase | "use Opus to read the source" |
| The same order of facts again, from the same saved plan | paraphrase | "reuse that plan with the same seed" |
| Number and length of samples | raw text | "5 samples of 200 tokens" |
| Another opinion on a grade | grade | "grade it again" |
| Colours showing which model wrote what | construction, paraphrase | "colour the text by source" |
| Where the text is saved | construction, paraphrase | "save it as memo.md" |

Every run also saves a report that shows which words came from which model. A paraphrase is checked against its source for
missing, changed and invented points.

### Sandboxes

A run needs the network, your Codex or Claude login, and write access to `~/.ghostdraft`. By default Codex blocks the network
and writes outside the project folder, so it should ask to run the command outside its sandbox. Approve that for the
ghostdraft command. If you have turned on a sandbox in Claude Code or Antigravity, allow the command there too.

### From the terminal

The launcher also works without an agent:

```bash
"$G" construction "A 300-word note to the board on warehouse automation" -o note.md
"$G" paraphrase essay.md -o rewrite.md
```

`write`, the V1 name of `construction`, still works.

### How a paraphrase works

1. **Work backwards.** One call reads the source and works out the request that could have led to it: a few sentences
   on what to write and which position to take, plus the few facts it rests on. Examples, asides, headings and order are
   dropped, unless you pass `--keep-headings` or the content is a sequence of events or steps.
2. **Construct.** The planner gets that request and runs `construction` on it, with the same prompt and settings.
3. **Check.** At submission, one call compares the text with the source. It reports anything the request asked for that
   is missing, and claims that are changed or invented, and the planner repairs them.

Details that aren't in the request are lost on purpose. If one has to survive, say so: "keep the Seoul example".

To see or edit the result of step 1 first, use `--brief-only`, then `--from-brief`. Neither the first step nor the check
uses the GPU.

### Sampling

`--temperature`, `--top-p` and `--min-p` set how the base model picks words, in every mode and in `base`. Without
`--temperature`, the planner chooses one for each draw, usually about 1.05. Below 1 the base model tends to repeat itself.
The default for `--top-p` is 0.95.
`--top-p 1 --min-p 0.02` allows rarer words but still drops the very unlikely ones. It has not been compared yet.

### Grade a paraphrase

`grade` compares a finished paraphrase with its source and scores it from 0 to 100 on meaning and fluency. It makes
one model call on your plan and doesn't use the GPU. `RUN` is a folder name in `~/.ghostdraft/runs`:

```bash
"$G" grade RUN
```

## The endpoint

`server/deploy.py` covers all of this. To run your own server instead, you need an OpenAI-style completions API,
for example [vLLM](https://docs.vllm.ai), with:

- `POST /v1/completions` and `GET /v1/models`, with the key sent as a bearer token
- [TildeAI/TildeOpen-30b](https://huggingface.co/TildeAI/TildeOpen-30b), served under the model name `base`
- a context of 8,192 tokens. In bfloat16 the weights take about 62 GB, so plan for an 80 GB GPU

**Use the corrected tokenizer.** vLLM loads the fast tokenizer, and the one that transformers converts from the stock
model files puts a stray space token between words, so the model reads and writes garbage. Download the model to a
local folder, unpack `server/tokenizer/tokenizer.json.gz` into it, and copy `server/tokenizer/tokenizer_config.json`
over the stock one. Then:

```bash
vllm serve /path/to/tildeopen-30b --served-model-name base --api-key your-key \
  --dtype bfloat16 --max-model-len 8192 --generation-config vllm
```

If the sample in step 4 of the install is gibberish, the stock tokenizer is the likely cause.

## Update

```bash
git -C ~/.agents/skills/ghostdraft pull
```

## Files

| Path | Contents |
|---|---|
| `SKILL.md` | The instructions your agent follows |
| `scripts/ghostdraft` | The launcher |
| `scripts/admin` | The owner's commands for a shared server |
| `docs/SETUP.md` | The setup guide for people with a code |
| `install.sh` | Installs or updates the skill, and connects it with a personal code |
| `ghostdraft/` | The engine. This repo is its source, so changes are made here |
| `docs/ENGINEERING.md` | Design notes, base-model behaviour, quality measurement and open work |
| `server/` | The Modal deployment of the base model, and the corrected tokenizer |
| `server/gateway/` | Personal codes and credits, for sharing your server with other people |
| `tests/` | Tests, with no GPU or model calls |
| `~/.ghostdraft/` | Outside this repo: your endpoint and key, the saved runs, the Python environment |

Run the tests from this folder:

```bash
UV_PROJECT_ENVIRONMENT=~/.ghostdraft/venv uv run python -m unittest discover tests
```

## Licence

[MIT](LICENSE). [TildeOpen-30B](https://huggingface.co/TildeAI/TildeOpen-30b) is a separate work by
Tilde, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `server/tokenizer/` are modified
from its tokenizer and stay under that licence.
