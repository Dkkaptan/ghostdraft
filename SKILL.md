---
name: ghostdraft
description: Drafts or rewrites prose with a two-model pipeline in which Claude or Codex plans and checks the piece and a base language model (TildeOpen-30B) supplies most of the wording. Two modes - construction of a new piece from a task, or paraphrase of an existing text from its content, in any format the user asks for (essay, memo, speech, video script). English, Turkish and other European languages. Use when the user types /ghostdraft or $ghostdraft, asks for ghostdraft by name, or asks to run a text through the base-model pipeline. Not for ordinary writing or editing requests, since every run uses a paid GPU and takes several minutes.
argument-hint: "[construction | paraphrase] [task, or path to a text]"
---

# Ghostdraft

Arguments: $ARGUMENTS

(If the line above shows only a placeholder, take the request from the user's message.)

A planner model (Claude, or GPT through Codex) plans the piece, draws passages from a base model and splices the good ones in word for
word. It writes only the connecting words and the facts itself. You start the run, wait, then check the
result. Don't write the piece yourself.

Everything goes through one launcher, `scripts/ghostdraft`, in the same folder as this SKILL.md. It works from
any folder, so call it by its absolute path and stay in the user's current folder. In the commands below, `$G`
is that path. Set it in the same command that uses it:

```bash
G="/absolute/path/to/this/skill/scripts/ghostdraft"   # the folder you read this SKILL.md from
"$G" --help
```

**If you are Codex**, add `--backend codex` after `construction` or `paraphrase`, so the planner runs on the user's
ChatGPT login. Use `--backend claude` only if the user asks for Claude.

**Never set up a server.** Don't run anything in `server/`, and don't have the user open a Modal account or rent a GPU,
unless they say themselves that they want to host their own. Normally they have an address and a personal code (`gd_...`) from
somebody whose server is already running. If a run cannot reach it, that is for the server's owner to fix.

## 1. Choose the mode

| The user wants | Command |
|---|---|
| A new piece from a task or notes (also when they say "write") | `construction` |
| An existing text said afresh, same content, in the same or another format | `paraphrase FILE` |

If it isn't clear which text or what task they mean, ask before starting. Choose sensible defaults for
everything else.

## 2. Prepare the input

- Save the task or source text to a file with your file-writing tool, in a temp folder. This avoids
  shell quoting problems. If the user named a file, use that file as it is.
- Sources must be plain text or Markdown. Convert a PDF or Word file to text first.
- For `construction`, put everything that matters in the task: language, length, reader, tone, format, and the facts to
  use. For `paraphrase`, put what the user asked for in `-i`, or in `--instructions-file` if it is long.
- The pipeline sees nothing else of this conversation, and it doesn't read AGENTS.md or CLAUDE.md. If the user has
  style or format rules there that fit this piece, copy them in. Don't add format rules of your own.
- Choose an output name in the user's current folder. `-o` never overwrites, so pick a new name.

## 3. Run it in the background

A run usually takes 5 to 10 minutes, plus 2 to 5 if the GPU is asleep. That is longer than a foreground
command may last, so run it in the background. Tell the user it has started and roughly how long it takes.

- **Claude Code:** set `run_in_background`, and wait for the notification instead of polling.
- **Codex, Antigravity and others:** keep the command running as a background terminal and check it about once
  a minute until it exits. Don't start it again because it is quiet.

The run needs the network, the user's Codex or Claude login, and write access to `~/.ghostdraft`. A sandbox that blocks
these makes it fail. In Codex, whose sandbox does so by default, request approval to run this command outside
the sandbox from the start. In other agents, do the same if a sandbox is on.

```bash
"$G" construction -f task.md -o memo.md
"$G" construction -f task.md -o memo.md -c report.md notes.md      # -c last: documents it may quote
"$G" paraphrase source.md -o rewrite.md -i "British spelling, first person"
"$G" paraphrase source.md -o script.md --length 900 -i "A YouTube script, spoken to camera by one person"
```

Options worth knowing (`--help` after a mode lists the rest):

| Option | Mode | Meaning |
|---|---|---|
| `--copy 0.75` | all | Target share of the wording from the base model |
| `--min-copy 80` | paraphrase | Hard minimum for that share. Off unless the user asks for it |
| `--length 600` | paraphrase | Target length in words. The default is about the source's length |
| `--keep-headings` | paraphrase | Keep the source's section headings and the order of its facts. Use it when the user wants the same structure |
| `--temperature 1.2` | all | Fix the base model's temperature for every draw. Leave it out unless the user names one: the planner then chooses |
| `--top-p 1 --min-p 0.02` | all | Let the base model use rarer words. Only if the user asks: it is untested |
| `--budget 40` | all | Most draws from the base model. The default is 30 |
| `--model NAME`, `--effort max` | all | The planner and how hard it thinks (`low` to `max`). The default effort is `xhigh` |
| `--extract-model NAME` | paraphrase | The model that works out the request behind the source and checks the result |
| `--seed 7` | paraphrase | Repeat the order of facts of an earlier run. Works only with the same `--from-brief` file. The seed is in that run's README |
| `--show` | all | Colour the printed text by which model wrote it. The run's `final.md` always has this |
| `--brief` | construction | The task is detailed content notes, so its own wording isn't counted |
| `--brief-only` | paraphrase | Only work out the request behind the source (JSON), without the GPU. `--from-brief FILE` reuses it |

The other commands, each with its own `--help`:

| The user wants | Command |
|---|---|
| A paraphrase scored | `grade RUN`, with `--redo` to judge it again, or `grade --all`. No GPU |
| Raw base-model text | `base "opening words" -n 5 -t 1.1 -m 200`: samples, temperature, tokens |
| The GPU awake before a run | `warm` |
| The credits left on a personal code | `credits` |
| To enter a new address and personal code | `connect ADDRESS CODE` |
| Past runs compared, or their reports rebuilt | `runs --last 5`, `report` |

Each run costs GPU time and Claude or ChatGPT plan usage. Do one run per request, and ask before starting several.

## 4. Check and hand over

1. Read the output file.
2. Check it against the task or source: facts, names, numbers, quotations, and whether a claim has
   changed or been added. The base model can slip in details nobody asked for. For a paraphrase, supporting
   details are left out on purpose; the author's position and main arguments may not be. The command's last lines say what its own check
   against the source found: look at anything listed there.
3. Don't polish the wording, because that replaces the text the user asked for with yours. Report
   problems with the exact line. Fix a plain factual error and say that you did.
4. Reply with the file path, the share of base-model wording (in the last lines of the command's output)
   and anything the user should look at. If they ask how it was made, say it plainly: both models are AI.

## If it fails

Report what happened and stop. Don't retry in a loop, because each attempt costs GPU time.

| Message | What to do |
|---|---|
| `GHOSTDRAFT_BASE_URL / ... missing` | No code is saved on this computer. Ask the user for the address and code they were given, then run `connect ADDRESS CODE`. If they have none, they ask whoever told them about Ghostdraft |
| `No credits left`, or `base model HTTP 402` | The user asks whoever gave them their code for more credits |
| `access code is not valid` or `switched off` | The same person has to send a new code. Then run `connect ADDRESS CODE` |
| `base model HTTP 401` | The key in `~/.ghostdraft/.env` is out of date. The user has to update it |
| Connection error, or still nothing after 20 minutes | A sandbox is blocking the network, the GPU server is down, or its credit has run out. Rule out the sandbox. Then the user tells the person who gave them their code. Only somebody who runs their own server checks its dashboard |
| `Operation not permitted` or `Read-only file system` | A sandbox is blocking the run. Ask to run it outside the sandbox |
| Claude login or usage-limit error | The user runs `claude` and `/login`, or waits for the limit to reset |
| `Codex failed` or `Codex command line not found` | The user installs the Codex command line and runs `codex login`, or waits for the plan limit to reset |
| `No submission` | The run ended without a finished text. Offer one retry with a higher `--budget` |
| `-o: ... already exists` | Choose another file name. Nothing was spent |

Every run is also kept in `~/.ghostdraft/runs/<time>/`, with the text coloured by source in `final.md`.
