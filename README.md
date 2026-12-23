# Ghostdraft

An agent skill for drafting prose with two models. Claude Opus plans the piece and checks it. A base language
model, TildeOpen-30B, supplies most of the wording, which is spliced in word for word.

It works in **Claude Code**, **OpenAI Codex** and **Google Antigravity**, and can:
- **write** a new piece from a task
- **paraphrase** a text from its content, without the writer seeing the original
- turn a text into a spoken **YouTube narration** script

Both models are AI. Say so wherever your school, publisher or client asks for disclosure.

## What you need

- macOS or Linux, with [uv](https://docs.astral.sh/uv/)
- **A Claude Pro or Max subscription, whichever agent you use.** Codex or Antigravity only starts the run. The
  engine itself calls Claude through your Claude Code login: install
  [Claude Code](https://code.claude.com/docs), run `claude` once, and sign in with `/login`. An
  `ANTHROPIC_API_KEY` is ignored.
- **Your own TildeOpen-30B endpoint** (see [The endpoint](#the-endpoint)). None is included, and the GPU time is
  yours to pay for.

## Install

**1. Clone the skill.** Codex and Antigravity both read `~/.agents/skills`, so one copy serves both:

```bash
mkdir -p ~/.agents/skills
git clone <this-repo-url> ~/.agents/skills/ghostdraft
```

**2. For Claude Code, link that copy** into its own skills folder:

```bash
mkdir -p ~/.claude/skills
ln -s ~/.agents/skills/ghostdraft ~/.claude/skills/ghostdraft
```

If you only use Claude Code, you can clone straight into `~/.claude/skills/ghostdraft` instead and adjust the
paths below.

**3. Save the endpoint's address and key:**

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

A run needs the network, your Claude login, and write access to `~/.ghostdraft`. By default Codex blocks the network
and writes outside the project folder, so it should ask to run the command outside its sandbox. Approve that for the
ghostdraft command. If you have turned on a sandbox in Claude Code or Antigravity, allow the command there too.

### From the terminal

The launcher also works without an agent:

```bash
"$G" write "A 300-word note to the board on warehouse automation" -o note.md
"$G" paraphrase essay.md -o rewrite.md
```

## The endpoint

Any server with an OpenAI-style completions API will do, for example [vLLM](https://docs.vllm.ai) on a rented GPU.
It has to provide:

- `POST /v1/completions` and `GET /v1/models`, with the key sent as a bearer token
- [TildeAI/TildeOpen-30b](https://huggingface.co/TildeAI/TildeOpen-30b), served under the model name `base`
- a context of 8,192 tokens. In bfloat16 the weights take about 62 GB, so plan for an 80 GB GPU

With vLLM, that is:

```bash
vllm serve /path/to/tildeopen-30b --served-model-name base --api-key your-key \
  --dtype bfloat16 --max-model-len 8192 --generation-config vllm
```

**Fix the tokenizer first.** vLLM loads the fast tokenizer, and the one that transformers converts from the stock
model files puts a stray space token between words, so the model reads and writes garbage. Serve the model from a
local folder with a corrected `tokenizer.json`, and check that it gives the same token ids as the original
sentencepiece tokenizer (`AutoTokenizer.from_pretrained(..., use_fast=False)`). If the sample in step 4 of the
install is gibberish, this is the likely cause.

## Update

```bash
git -C ~/.agents/skills/ghostdraft pull
```

## Files

| Path | Contents |
|---|---|
| `SKILL.md` | The instructions your agent follows |
| `scripts/ghostdraft` | The launcher |
| `ghostdraft/` | The engine. These files are generated, so edits here are replaced by the next build |
| `tests/` | Tests, with no GPU or model calls |
| `~/.ghostdraft/` | Outside this repo: your endpoint and key, the saved runs, the Python environment |

Run the tests from this folder:

```bash
UV_PROJECT_ENVIRONMENT=~/.ghostdraft/venv uv run python -m unittest discover tests
```

## Licence

[MIT](LICENSE). TildeOpen-30B is a separate work by Tilde, under CC BY 4.0.
