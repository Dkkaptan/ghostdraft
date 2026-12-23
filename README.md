# Ghostdraft

An agent skill for drafting prose with two models. A planner (Claude Opus, or GPT-6-Astra through Codex) plans
the piece and checks it. A base language model, TildeOpen-30B, supplies most of the wording, which is spliced in word for word.

It works in **Claude Code**, **OpenAI Codex** and **Google Antigravity**, and can:
- **write** a new piece from a task
- **paraphrase** a text from its content, without the writer seeing the original
- turn a text into a spoken **YouTube narration** script

## What you need

- macOS or Linux, with [uv](https://docs.astral.sh/uv/)
- **One of two logins for the planner:**
  - **Codex, with ChatGPT.** Install the [Codex command line](https://developers.openai.com/codex/cli) and run
    `codex login`. A run started from inside Codex uses this. An `OPENAI_API_KEY` is ignored.
  - **Claude Pro or Max.** Install [Claude Code](https://code.claude.com/docs), run `claude` once, and sign in with
    `/login`. Runs started anywhere else use this, including from Claude Code and Antigravity. An
    `ANTHROPIC_API_KEY` is ignored.

  `--backend codex` or `--backend claude` overrides the choice.
- **Your own TildeOpen-30B endpoint.** This repo has a script that deploys one on [Modal](https://modal.com), or you
  can bring your own (see [The endpoint](#the-endpoint)). You pay for the GPU time.

## Install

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
/ghostdraft write a 300-word note to the board on warehouse automation
/ghostdraft paraphrase notes/essay.md
/ghostdraft youtube scripts/kodak.md, about 6 minutes
```

In Codex:

```
$ghostdraft paraphrase notes/essay.md
```

The finished text is saved in the folder you called it from. A run takes about 5 to 10 minutes, plus the time your
GPU needs to start.

### Sandboxes

A run needs the network, your Codex or Claude login, and write access to `~/.ghostdraft`. By default Codex blocks the network
and writes outside the project folder, so it should ask to run the command outside its sandbox. Approve that for the
ghostdraft command. If you have turned on a sandbox in Claude Code or Antigravity, allow the command there too.

### From the terminal

The launcher also works without an agent:

```bash
"$G" write "A 300-word note to the board on warehouse automation" -o note.md
"$G" paraphrase essay.md -o rewrite.md
```

### Check a paraphrase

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
| `ghostdraft/` | The engine. Generated, except `grade.py` and `grade_prompts.py`, so don't edit the other files here |
| `docs/ENGINEERING.md` | Design notes, base-model behaviour, quality measurement and open work |
| `server/` | The Modal deployment of the base model, and the corrected tokenizer |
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
