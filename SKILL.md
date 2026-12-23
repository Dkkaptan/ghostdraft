---
name: ghostdraft
description: Drafts or rewrites prose with a two-model pipeline in which Claude or Codex plans and checks the piece and a base language model (TildeOpen-30B) supplies most of the wording. Three modes - write a new piece from a task, paraphrase an existing text from its content, or turn a text into a spoken YouTube narration script. English, Turkish and other European languages. Use when the user types /ghostdraft or $ghostdraft, asks for ghostdraft by name, or asks to run a text through the base-model pipeline. Not for ordinary writing or editing requests, since every run uses a paid GPU and takes several minutes.
argument-hint: "[write | paraphrase | youtube] [task, or path to a text]"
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

**If you are Codex**, add `--backend codex` after `write` or `paraphrase`, so the planner runs on the user's
ChatGPT login. Use `--backend claude` only if the user asks for Claude.

## 1. Choose the mode

| The user wants | Command |
|---|---|
| A new piece from a task or notes | `write` |
| An existing text said afresh, same content | `paraphrase FILE` |
| An existing text as a script to say on camera | `paraphrase FILE --youtube` |

If it isn't clear which text or what task they mean, ask before starting. Choose sensible defaults for
everything else.

## 2. Prepare the input

- Save the task or source text to a file with your file-writing tool, in a temp folder. This avoids
  shell quoting problems. If the user named a file, use that file as it is.
- Sources must be plain text or Markdown. Convert a PDF or Word file to text first.
- For `write`, put everything that matters in the task: language, length, reader, tone, and the facts to
  use. The pipeline sees nothing else of this conversation.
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
"$G" write -f task.md -o memo.md
"$G" write -f task.md -o memo.md -c report.md notes.md      # -c last: documents it may quote
"$G" paraphrase source.md -o rewrite.md -i "British spelling, first person"
"$G" paraphrase source.md -o script.md --youtube --minutes 6
```

Options worth knowing (`--help` after a mode lists the rest):

| Option | Mode | Meaning |
|---|---|---|
| `--copy 0.75` | all | Target share of the wording from the base model (narration: 0.60) |
| `--min-copy 80` | paraphrase | Hard minimum for that share. Off unless the user asks for it |
| `--length 600` | paraphrase | Target length in words |
| `--freedom hook\|cta\|loose` | youtube | `hook` (default): the opening may preview a later fact. `cta`: also one call to action. `loose`: also asides and light humour |
| `--brief` | write | The task is detailed content notes, so its own wording isn't counted |
| `--brief-only` | paraphrase | Only extract the content brief as JSON, without the GPU. `--from-brief FILE` reuses it |

Each run costs GPU time and Claude or ChatGPT plan usage. Do one run per request, and ask before starting several.

## 4. Check and hand over

1. Read the output file.
2. Check it against the task or source: facts, names, numbers, quotations, and whether a claim has
   changed or been added. The base model can slip in details nobody asked for.
3. Don't polish the wording, because that replaces the text the user asked for with yours. Report
   problems with the exact line. Fix a plain factual error and say that you did.
4. Reply with the file path, the share of base-model wording (in the last lines of the command's output)
   and anything the user should look at. If they ask how it was made, say it plainly: both models are AI.

## If it fails

Report what happened and stop. Don't retry in a loop, because each attempt costs GPU time.

| Message | What to do |
|---|---|
| `GHOSTDRAFT_BASE_URL / ... missing` | The endpoint isn't configured. Point the user to "Set up" in this skill's README.md |
| `base model HTTP 401` | The key in `~/.ghostdraft/.env` is out of date. The user has to update it |
| Connection error, or still nothing after 20 minutes | A sandbox is blocking the network, the GPU server is down, or its credit has run out. Rule out the sandbox, then have the user check their GPU host's dashboard |
| `Operation not permitted` or `Read-only file system` | A sandbox is blocking the run. Ask to run it outside the sandbox |
| Claude login or usage-limit error | The user runs `claude` and `/login`, or waits for the limit to reset |
| `Codex failed` or `Codex command line not found` | The user installs the Codex command line and runs `codex login`, or waits for the plan limit to reset |
| `No submission` | The run ended without a finished text. Offer one retry with a higher `--budget` |
| `-o: ... already exists` | Choose another file name. Nothing was spent |

Every run is also kept in `~/.ghostdraft/runs/<time>/`, with the text coloured by source in `final.md`.
