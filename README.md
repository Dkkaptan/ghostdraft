# Ghostdraft

An agent skill for drafting prose with two models. A planner (Claude Opus, or GPT-6-Astra through Codex) steers the piece
and assembles it. A base language model, TildeOpen-30B, supplies most of the wording, which is taken over word for word.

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
- **An address and a personal code** from somebody who runs a Ghostdraft server. One credit is one piece. You don't need a
  GPU, a Modal account or a server of your own.

## Install

Paste this into Claude Code or Codex, with the address and code you were given:

```
Please install the Ghostdraft skill for me. The installer is
https://raw.githubusercontent.com/Dkkaptan/ghostdraft/main/install.sh (read it first if you like).
Run it with my address and code:
curl -fsSL https://raw.githubusercontent.com/Dkkaptan/ghostdraft/main/install.sh | sh -s -- ADDRESS CODE
The server is already running, so don't set one up. Then tell me how to use it.
```

Restart the app afterwards. [docs/SETUP.md](docs/SETUP.md) goes through it step by step. The same command without `-s -- ADDRESS CODE` updates the skill later.

Ask your agent how many credits are left. A credit covers a piece of up to 40 calls to the base model, which is where a run
stops by itself. It is taken at the first call, and given back if the base model never answers.

No code, and you want to pay for a GPU server yourself? See [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md).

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

The finished text is saved in the folder you called it from. A run takes about 5 to 10 minutes, plus the time the
GPU needs to start.

### What you can ask for

Say it in plain words. Your agent turns it into the right settings.

- "write a memo to the board on warehouse automation, about 300 words, from these facts: …"
- "paraphrase essay.md as a YouTube script, first person, and keep the Seoul example"
- "use report.md as a source", for a document it may quote or shorten
- "show me the request first", to see and edit what a paraphrase will be written from
- "at least 80% base model", a hard minimum. Without it, 90% is only a target, and a text can end up well below. The price: the
  planner may leave out facts to reach it, so it isn't recommended for most pieces
- "use Codex", "maximum effort", "temperature 1.2", "repetition penalty 1.05", "colour the text by source"
- "how many ghostdraft credits do I have?", "compare my last five runs"

Give it your facts and wishes, and little else. Every extra rule leaves the base model less room, and more of the text
is then the planner's own. `--help` lists every setting.

Each run also saves a report that shows which words came from which model.

### Sandboxes

A run needs the network, your Codex or Claude login, and write access to `~/.ghostdraft`. By default Codex blocks the network
and writes outside the project folder, so it should ask to run the command outside its sandbox. Approve that for the
ghostdraft command. If you have turned on a sandbox in Claude Code or Antigravity, allow the command there too.

### From the terminal

The launcher also works without an agent:

```bash
G=~/.agents/skills/ghostdraft/scripts/ghostdraft
"$G" construction "A 300-word note to the board on warehouse automation" -o note.md
"$G" paraphrase essay.md -o rewrite.md
```

`write`, the V1 name of `construction`, still works.

### How a paraphrase works

1. **Work backwards.** One call reads the source and works out the request that could have led to it: a few sentences
   on what to write and which position to take, plus the few facts it rests on. Examples, asides, headings and order are
   dropped. `--keep-headings` keeps headings and order, and a sequence of events or steps always stays in order.
2. **Construct.** The planner gets that request and runs `construction` on it, with the same prompt and settings.
3. **Compare.** When the text is final, one call compares it with the source and tells you what is changed, added or left out.
   Nothing is rewritten because of it.

Details that aren't in the request are lost on purpose. If one has to survive, say so: "keep the Seoul example". If they all have
to, ask for a construction from your list of facts.

To see or edit the result of step 1 first, use `--brief-only`, then `--from-brief`. Neither the first step nor the comparison
uses the GPU.

### Sampling

`--temperature`, `--top-p` and `--min-p` set how the base model picks words, in every mode and in `base`. Without
`--temperature`, the planner chooses one for each draw, usually about 1.05. Below 1 the base model tends to repeat itself.
The default for `--top-p` is 0.95.
`--top-p 1 --min-p 0.02` allows rarer words but still drops the very unlikely ones. It has not been compared yet.

Two penalties make the base model repeat itself less. Both are off, but the planner may turn them on for a draw. A value you set
holds for every draw, and "off" (`1` and `0`) keeps the planner from using them.

- `--repetition-penalty 1.05` acts on every word that is already in the prompt or the draw, so also on names and figures. High
  values break sentences.
- `--frequency-penalty 0.2` acts only on words that the draw itself has used, and grows with each use.

They need a server from after version 1.2.0. An older one leaves them out, and the run says so.

All settings in one place: [docs/PARAMETERS.md](docs/PARAMETERS.md).

## Update

Run the install line again, without `-s -- ADDRESS CODE`. If you cloned the repo, use `git pull`.

## Files

| Path | Contents |
|---|---|
| `SKILL.md` | The instructions your agent follows |
| `scripts/ghostdraft` | The launcher |
| `scripts/admin` | The owner's commands for a shared server |
| `docs/SETUP.md` | The setup guide for people with a code |
| `docs/SELF_HOSTING.md` | For people who run a server of their own |
| `install.sh` | Installs or updates the skill, and connects it with a personal code |
| `ghostdraft/` | The engine. This repo is its source, so changes are made here |
| `docs/ENGINEERING.md` | Design notes, base-model behaviour, quality measurement and open work |
| `server/` | The Modal deployment of the base model, and the corrected tokenizer |
| `server/gateway/` | Personal codes and credits, for sharing your server with other people |
| `tests/` | Tests, with no GPU or model calls. Only `smoke_offline.py` uses your plan |
| `~/.ghostdraft/` | Outside this repo: your endpoint and key, the saved runs, the Python environment |

Run the tests from this folder:

```bash
UV_PROJECT_ENVIRONMENT=~/.ghostdraft/venv uv run python -m unittest discover tests
```

## Licence

[MIT](LICENSE). [TildeOpen-30B](https://huggingface.co/TildeAI/TildeOpen-30b) is a separate work by
Tilde, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `server/tokenizer/` are modified
from its tokenizer and stay under that licence.
