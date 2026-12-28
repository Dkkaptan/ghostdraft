---
name: ghostdraft
description: Drafts or rewrites prose with a two-model pipeline in which Claude or Codex plans and checks and a base language model (TildeOpen-30B) supplies most of the wording. Constructs a new piece from a task, or paraphrases an existing text, in any format (essay, memo, speech, video script), in English, Turkish or other European languages. Use when the user types /ghostdraft or $ghostdraft, asks for ghostdraft by name, or asks to run a text through the base-model pipeline. Not for ordinary writing or editing requests, since every run uses a paid GPU and takes several minutes.
argument-hint: "[construction | paraphrase] [task, or path to a text]"
---

# Ghostdraft

Arguments: $ARGUMENTS

(If the line above shows only a placeholder, take the request from the user's message.)

A planner model builds the piece out of passages drawn from a base model. You prepare the input, start one run and
check the result. Don't write the piece yourself.

**Never set up a server.** Don't run anything in `server/`, and don't have the user open a Modal account or rent a GPU,
unless they say themselves that they want to host their own. Normally they have an address and a personal code
(`gd_...`) for somebody else's server.

## Input

- A new piece: `construction -f TASKFILE`. An existing text said afresh: `paraphrase FILE`. If it isn't clear which
  text or task they mean, ask.
- The task file is the user's request, not your specification of it. Give their words and facts as they gave them.
  Every line you add becomes one more requirement on the writer, so add no outline, length, tone or writing advice of
  your own, and no facts from your own knowledge. If the piece needs facts you don't have, ask.
- The run sees nothing else: not this conversation, AGENTS.md or CLAUDE.md. Add from them only what the user would
  expect this piece to follow or use, such as a spelling or a fact mentioned earlier. State the language if the
  request doesn't show it.
- A document the user wants quoted, edited or shortened goes in with `-c FILE`, not into the task: the task's own wording
  never counts as borrowed.
- `paraphrase` keeps the position and main arguments and drops supporting detail on purpose. What the user asked for,
  including any detail that must survive, goes in `-i`. For a text whose facts must all survive, use `construction` with
  the facts as a plain list.
- Files must be plain text or Markdown.

## Run

The launcher is `scripts/ghostdraft` in this SKILL.md's folder. Call it by its absolute path from the user's current
folder. `--help`, also after a mode, lists the options and the other commands (credits, raw samples, past runs).
Set an option only when the user asks for what it does.

"Aim for 80% base model" is a target: `--copy 0.8`. "At least 80%" is a hard minimum: `--min-copy 80`. Runs often end below
their target and never below a minimum, but the planner may leave out facts to reach it. Don't suggest it yourself, and
check the facts with more care after such a run.

```bash
G="/absolute/path/of/this/folder/scripts/ghostdraft"
"$G" construction -f task.md -o memo.md
"$G" paraphrase source.md -o rewrite.md -i "British spelling, first person"
```

If you are Codex, add `--backend codex`. Do one run per request and ask before starting several: each costs GPU time,
plan usage and, with a personal code, a credit. A `--budget` over 40 can take a second credit.

A run takes 5 to 10 minutes, plus 2 to 5 if the GPU is asleep, so **run it in the background** and tell the user.

- **Claude Code:** set `run_in_background` and wait for the notification instead of polling.
- **Codex, Antigravity and others:** keep it running as a background terminal and check about once a minute until it
  exits. Don't start it again because it is quiet.

It needs the network, the user's Codex or Claude login and write access to `~/.ghostdraft`. If a sandbox is on, as
Codex's is by default, request approval to run the command outside it from the start.

## Hand over

1. Read the output and check it against the task or source: facts, names, numbers, quotations, changed or added
   claims. The base model invents details. After a paraphrase, the last lines list where the text differs from the
   source: nothing has been changed because of them, so pass on what matters.
2. Don't polish the wording, because that replaces the text the user asked for with yours. Report problems with the
   exact line. Fix a plain factual error and say that you did.
3. Reply with the file path, the share of borrowed wording (in the last lines of output) and anything to look at. A
   low share, or the warning that nothing comes from the base model, means that much of the text is the planner's own: say
   so. If asked how it was made: both models are AI.

Each run is kept in `~/.ghostdraft/runs/<time>/`; `final.md` there colours the text by who wrote it.

## If it fails

"No text reached your minimum": the last draft is in the `not-submitted.md` it names. Offer that, or a lower minimum.

Most messages say what to do. Report what happened and stop, because a retry is a new piece and costs again.

- Code missing, refused or out of credits: the person who runs their server gives out codes and credits. A new code
  is saved with `connect ADDRESS CODE`.
- Connection error, or nothing after 20 minutes: rule out the sandbox. Otherwise it is for the server's owner to fix.
- `The base model never answered`: no text was made, and normally no credit is taken. If one is missing, the server's owner can
  give it back.
- `No submission`: the message names the last draft, if there is one. Offer one retry.
