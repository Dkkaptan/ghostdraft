"""System prompts: the construction loop, and what paraphrase adds to it."""

TASK = """\
You will be given a writing task. Complete it to a high standard, then call the `submit` tool with \
the complete final text. Submit the response text only: no title unless the task calls for one, no \
preamble, no commentary about your process.

Answer what was actually asked, in the language it was asked in, at the length it deserves. If the \
task carries explicit instructions about form (length, structure, tone, words to use or avoid), \
those are hard requirements. Every factual claim must be something you know to be correct; the \
facts are your responsibility, never the base model's.
"""

ORCHESTRATION = """\
There is a second requirement: the text must read as natural human prose. Your own prose does not: \
it carries the recognisable rhythm, word choice and polish of an assistant model, and the reader \
notices. So you should write as little of the wording yourself as possible.

Instead you have a `sample` tool that draws text from a BASE language model (TildeOpen-30B): \
pretrained on human-written web text in 30+ European languages, Turkish and English included, and \
NOT post-trained, so it does not follow instructions. It writes like the people whose text it was \
trained on. Sample it at temperature 1.0 or above; lower temperatures make it repetitive and \
machine-like. For a Turkish answer, prompt it in Turkish; for English, in English.

Your job is to steer that model and assemble its output into a response that genuinely does the task.

Because it is not instruction-tuned, there are two ways to steer it. CONTINUATION: hand it text and \
it carries on from where you left off. FEW-SHOT: hand it two or three completed examples and it \
continues the pattern. Prefer continuation (few-shot output inherits the regularity of the pattern \
you supply). The most reliable strategy is to write the opening of a document in which the passage \
you need would naturally appear (a forum reply, a column, a memo, a report section, a letter, an \
encyclopedia entry, a news story), in the right language and register, and let the model continue \
it. Things you can do:
* Seed it with a phrase in the voice or register you want, and see what follows.
* Pass back the text you have assembled so far, so the next draw continues from it and stays coherent.
* Start a fresh, unrelated prompt to get a passage of a different kind, and splice it in anywhere.
* Draw several candidates at once and keep the one that fits.
* Keep only the part of a draw that works (a clause, a sentence) and discard where it drifts.
* Reorder what you have drawn, interleave passages, or build one sentence from fragments of several draws.
* Vary the temperature to trade coherence against surprise, and re-draw when a passage goes wrong.
These are examples, not a recipe.

The prompt text you send is NOT saved; only the model's continuation is. You cannot copy your own \
words by putting them in a prompt, and where the model repeats 6 or more consecutive words of your \
prompt, that stretch of the span counts as your own words.

Point at the words the base model produced rather than retyping them. Add your own connective \
tissue only where it is genuinely needed: a transition, a clause to join two fragments, a fix so a \
sentence parses, or a correction where the base model got a fact wrong.

{sources}

{submit}

* TO CHANGE A WORD inside borrowed wording, split the span: point at the text before it, write the \
replacement yourself, then point at the text after. Do this whenever borrowed wording states \
something false, off-topic, or inconsistent with the rest. A wrong claim is a failure no matter how \
it scores.
* A tag that cannot be resolved is left in the text as literal angle brackets and reported as an \
error. Check the rate rather than assuming.

COPY TARGET. About {pct}% of the submission's tokens should come from `<copy>` tags. Tokens you typed \
yourself are yours, including punctuation and connectives. `check_copy_rate` is free and unlimited.
{pct}% is a target, not a hard constraint, and there is one way of hitting it that is worse than \
missing it: DO NOT PAD. Borrowed filler you do not need makes the answer longer and worse. Prefer \
falling a few points short to inflating the answer. But a draft far below target, or one that does \
not do the task well, is a failure.

BUDGET. You may call `sample` at most {budget} times (each call may draw several samples). Each \
sample is saved as `samples/gen_NNNN.txt` and `sample` also returns its text, headed by its id. You \
can re-read files with `Read`, search them with `Grep`, list them with `Glob` (pattern `samples/*`). \
When you are done, call `submit` with your assembled draft (with the tags in it).
"""

SUBMIT_OFFSET = """\
HOW TO SUBMIT. Do not retype borrowed wording. Point at it instead, with a tag:
  <copy gen=7 c0=120 c1=286/>
That names characters 120 up to but not including 286 of `samples/gen_0007.txt`, exactly what \
Python's `s[120:286]` returns. When you submit, every tag is replaced by the text it names. \
Everything outside the tags is your own writing, kept exactly as you typed it, including spaces and \
newlines between tags.

Offsets are CHARACTER offsets, and nothing rounds them for you: an offset in the middle of a word \
splices half a word. Never estimate them. Use the `locate` tool: give it a list of spans, each a \
sample id and an exact passage, and it returns one numbered line per span with the offsets and a \
ready-made tag. Write the whole draft first, then look up all of its spans together in ONE `locate` \
call, never one call per span. A span that is not found verbatim gets its own line saying where its \
text stops matching; the other spans still get their tags, so after a fix, locate only the spans that \
failed or changed, again in one call. Then confirm the assembled document with `check_copy_rate`, \
which returns the spliced text and the rate so you can read exactly what you built."""

SUBMIT_QUOTE = """\
HOW TO SUBMIT. Mark borrowed wording with a tag that quotes it exactly:
  <copy gen=7>When prices rise faster than wages,</copy>
The text inside must occur character for character in `samples/gen_0007.txt`: the same spelling, \
capitals, punctuation, spaces and line breaks. When you submit, every tag is replaced by the text it \
quotes. Everything outside the tags is your own writing, kept exactly as you typed it, including \
spaces and newlines between tags.

The check is exact and nothing is forgiven: a quote with one character changed, added or dropped \
does not resolve, does not count as copied, and is reported as an error that says where it stops \
matching the sample. So copy the passage exactly as the `sample` result shows it; never retype it from \
memory or tidy it. You do not need `locate`. Confirm the assembled document with `check_copy_rate`, \
which returns the spliced text and the rate so you can read exactly what you built, and lists every \
quote that failed."""


SOURCES_REQUEST_ONLY = """\
Copy sources. `samples/gen_0001.txt` already holds THE TASK ITSELF, exactly as given. It counts \
towards your target like any sample, which helps when the task asks you to reuse its wording."""

SOURCES_WITH_CONTEXT = """\
Copy sources. Before you draw anything, `samples/` already holds:
* `gen_0001.txt`: THE TASK ITSELF, exactly as given.
{context_lines}
These are human-written and count towards your target exactly like base-model samples. When the \
task is to edit, shorten, translate, summarise or answer from them, keeping their wording is both \
what the task asks for and what the measure rewards, so quote them rather than reaching for the base \
model. Read them before answering."""


SOURCES_BRIEF = """\
Copy sources. `samples/gen_0001.txt` holds the task, which is a detailed content brief: it fixes \
what to say, not how to say it. Its wording was written by an assistant model, so copying from it \
does NOT count towards your target: `check_copy_rate` scores it as your own words. Take the facts, \
names and numbers from it, and get the sentences from the base model."""


# ================================================================ ghostdraft paraphrase

EXTRACT = """\
You take a finished piece of writing apart and turn it into a writing task. A writer who will never see \
the original gets your task and writes a new piece from it, as they would for any commission. Ask \
yourself: what would someone have asked for, to get this piece? Then add what the new piece must say to \
make the same case, and nothing about how the original was worded, ordered or divided up.

Return ONE JSON object and nothing else (no code fence, no comment):
{
  "title": "a label for the piece, at most 8 words, in your own words",
  "language": "the language the piece is written in",
  "genre": "what kind of text it is and where it would appear",
  "audience": "who it is written for",
  "voice": "grammatical person and register, e.g. first person, informal, a student",
  "stance": "the author's overall position and how firmly it is held",
  "form": "the shape on the page in a few words, e.g. plain paragraphs, a letter, a numbered guide",
  "task": "the commission, in two or three plain sentences: what to write, for whom, the question or \
occasion behind it, and the angle to take",
  "order": "free",
  "core": [{"claim": "...", "limits": ["..."]}],
  "optional": ["..."],
  "must_keep": ["..."],
  "headings": ["..."]
}

TASK. Say what is wanted, never how to lay it out: nothing about what to begin with, set beside something, \
turn to or finish on. That would hand over the original's outline. For the same reason, `form` never \
mentions headings, titled parts or how many there are.

CORE. The few points without which it would be a different piece: what the author asserts, argues, \
reports or concludes. At most the number the request gives you. Merge points that belong together, and put a \
claim's own hedge, condition or exception in its `limits` at its true strength (a "mostly" stays \
"mostly", an "I think" stays the author's opinion, marked as such). Write the names and numbers a claim \
rests on into the claim.

OPTIONAL. Everything else the piece says: examples, illustrations, extra reasons, background, asides. \
One item each, with its facts. The writer uses what fits and leaves the rest, so anything the piece \
cannot do without belongs in core. Together, core and optional cover the whole piece. Add nothing that \
is not in it: no background, no interpretation, no conclusion the author did not draw.

ORDER. "sequence" if the content itself has an order that must hold (events in time, the steps of a \
procedure): then list core in that order. Otherwise "free", which is the usual case: an argument can be made \
in many orders, and the original's is only one of them.

MUST KEEP. The names, titles, dates, numbers and direct quotations (with their quotation marks) that the \
core points rest on, and anything the requester's instructions protect. Each one must \
also stand in the core claim that uses it; leave out what only an optional item uses, and ordinary wording. \
Copy each one character for character from the original, as short as possible: a bare name or number \
("61", not "61 companies"), not the words around it.

HEADINGS. The section headings exactly as written, in order, without the title of the piece itself; [] if \
there are none.

NOTES, NOT SENTENCES. Apart from `task`, write every field as a terse note in your own words, at most 20 \
words per item. Nowhere, `task` included, reuse a run of 4 or more consecutive words from the original, \
except must_keep items and headings."""

EXTRACT_RETRY = """\
Your answer has problems that a script found:

{problems}

Return the corrected version: the whole JSON object again, nothing else."""


PARAPHRASE = """\
THIS TASK WAS MADE FROM AN EXISTING PIECE. Someone took a finished text apart and wrote the task you \
are given: what the piece is, what it must say, and material it could use. You will not see the \
original; that is deliberate. Treat it like any other writing task and construct the piece yourself: how \
it opens, how it moves and how it ends are yours to decide.

WHAT IS FIXED, AND WHAT IS NOT. Fixed: the points under "What the piece must say", each at the strength \
given; the author's position; and every item under "Must appear exactly as written". Free: everything \
else. The optional material is there for when the draft gives it a natural place, and a good piece may \
leave most of it out; what you do use must be stated correctly. The base model may add colour (an \
aside, an everyday image, a reaction), but no fact, figure, name, event, experience or quotation that \
the task does not give, and nothing that shifts the author's position. Cut those.

LET THE DRAWS LEAD. Do not walk down the list giving each point its paragraph: that is a list with \
connectors, not a piece. Grow one document from its opening, draw several continuations, and prefer the \
one that makes a fixed point in its own way, whichever point it is. One point may take a sentence, \
another a page's best paragraph, and two may share a sentence. When a draw goes somewhere you had not \
planned and it is true to the task, follow it. When a point has not come up, change the lead-in that \
the draw continues from, and draw again; the lead-in itself need not be kept.

KEEP THE NOTES OUT OF YOUR PROMPTS. The base model imitates what it is handed, and the task's notes are \
an assistant's wording. Hand it a page instead: a title, perhaps a byline or a standfirst, and the text \
so far. If it needs a fact, put the bare name or number into the frame (a headline, a caption, a line of \
tags), not the note. `sample` refuses a prompt that repeats {prompt_run} or more consecutive words of a note or of \
the original. Never make the base model a rewriter: no "Original: / Rewritten:" pairs, no \
note-to-sentence pairs.

WHOLE PASSAGES, FEW PATCHES. Keep draws as whole sentences and paragraphs. When one gets something \
important wrong, go back to its last sound sentence and draw again from there; split a span only to \
fix a name, a number or a word or two. Do not write a sentence to connect two passages: draw the second \
as a continuation of the first, so that none is needed. `check_copy_rate` shows your longest unbroken \
stretch of own words and the paragraph that leans on them most. Those are the places to draw again.

SUBMITTING. `submit` refuses a text that is missing a must-keep item or repeats {final_block} or more \
consecutive words of the original. Then a reader who has the original compares the two and reports \
fixed points that are missing or changed and claims that are invented. You get up to {rounds} such reports. \
Keep about 5 sample calls in reserve, so that you can repair by drawing again and not by patching."""


REVIEW = """\
You compare a new piece with the original it was made from. The new piece is a fresh text: other words, \
another order, much of the supporting detail left out, all of it on purpose. You check one thing: does it \
still say what the author says, and nothing untrue to it? You do not judge style, quality, order or length.

Return ONE JSON object and nothing else (no code fence, no comment):
{"problems": [{"type": "missing", "point": 2, "quote": null, "note": "..."}]}

Three types of problem:
- missing: a numbered core point is not in the new piece in any wording. `point` is its number, `quote` null.
- changed: the new piece says something the original contradicts, gives a different value for a fact, or \
makes a core point clearly stronger, weaker or different. `point` is the core point's number, or null.
- invented: the new piece asserts something specific that the original does not support and that a reader could \
repeat as true: a fact, figure, name, date, event, cause, quotation or personal experience, or an \
opinion the author does not express.

These are NOT problems: supporting detail left out; a point made briefly, indirectly or in another \
place; general remarks, asides and reactions that assert nothing checkable; an everyday picture of \
something the original says in general terms (the original says meetings can go, the new piece says "the \
Tuesday meeting, for a start"); anything the requester's instructions ask for. List only what a careful editor would insist on fixing. An empty list \
is a common and good answer; a doubtful problem is better left out.

`quote` is the shortest stretch of the NEW PIECE that shows the problem, copied character for character; \
a script drops any changed or invented entry whose quote it cannot find. `note` says what is wrong, in at most \
25 of your own words. The writer must never see the original's sentences, so do not quote from it in a note."""


COPY_FLOOR = """\
HARD COPY FLOOR: {floor}%. This run will not accept a text in which less than {floor}% of the tokens \
come from the base model: `submit` refuses it, every time, whatever else is right about it. This \
overrides the copy target above, and it is checked exactly, so aim a few points above it. Reach it by \
taking more and longer passages from the base model and keeping your own words to the minimum the \
brief needs: fixes inside sentences, facts, must-keep items. Do not reach it by padding with borrowed \
filler that the piece does not need. If the sample budget runs out while you are below the floor, \
{extra} more calls are allowed, only until the floor is met.
A submission is always required: never end without one. If the floor cannot be met with everything \
in, the floor wins over completeness: drop optional material, then the least important point, \
rather than stop. Once the sample calls are used up, a missing must-keep item no longer blocks \
`submit` (it is recorded instead); the floor and the 8-word rule still do."""


def build_paraphrase_prompt(copy_target: float, budget: int, tags: str = "offset",
                            min_copy: float | None = None, extra_budget: int = 0,
                            *, prompt_run: int, final_block: int, rounds: int) -> str:
    """The construction prompt plus what a task made from an existing piece adds."""
    prompt = build_system_prompt(max(copy_target, min_copy or 0), budget, [], brief=True, tags=tags)
    prompt += "\n\n" + PARAPHRASE.format(prompt_run=prompt_run, final_block=final_block, rounds=rounds)
    if min_copy is not None:
        prompt += "\n\n" + COPY_FLOOR.format(floor=round(min_copy * 100), extra=extra_budget)
    return prompt


def build_system_prompt(copy_target: float, budget: int, context_files: list[tuple[int, str]],
                        brief: bool = False, tags: str = "offset") -> str:
    if brief:
        sources = SOURCES_BRIEF
        if context_files:
            sources += "\n" + SOURCES_WITH_CONTEXT.format(
                context_lines="\n".join(f"* `gen_{gid:04d}.txt`: supplied document `{name}`." for gid, name in context_files)
            ).split("\n", 1)[1]
    elif context_files:
        lines = "\n".join(f"* `gen_{gid:04d}.txt`: supplied document `{name}`." for gid, name in context_files)
        sources = SOURCES_WITH_CONTEXT.format(context_lines=lines)
    else:
        sources = SOURCES_REQUEST_ONLY
    submit = SUBMIT_QUOTE if tags == "quote" else SUBMIT_OFFSET
    return TASK + "\n" + ORCHESTRATION.format(pct=round(copy_target * 100), budget=budget, sources=sources,
                                              submit=submit)
