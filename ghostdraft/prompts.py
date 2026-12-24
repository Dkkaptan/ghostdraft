"""System prompts: the construction loop, and paraphrase's calls before and after it."""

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

BACKTRANSLATE = """\
You are given a finished piece of writing. Work backwards to the request behind it: what somebody would \
have typed to commission this piece before a word of it existed. A writer who will never see the piece \
gets your request, and nothing else, and writes from it.

Return ONE JSON object and nothing else (no code fence, no comment):
{"instruction": "...", "facts": ["..."], "order": "free", "headings": ["..."]}

INSTRUCTION. Two or three plain sentences, the way a busy author asks for something in their own name \
("my view", never "he" or "she"): the kind of text and who reads it, the language and voice, the question it \
answers, the position it takes, and the one or two arguments that carry that position. Keep the position at \
its true strength: "on the whole" must not become "always", and a personal opinion is asked for as one. \
Always name the language. Never say how to lay the \
piece out: not what to open with, set beside something or end on, and nothing about paragraphs or \
headings. Leave the length out; it is added later.

FACTS. The names, numbers, dates, events and direct quotations that the argument rests on and the writer \
could not know you want. One bare note each, with what came of it, such as "Lisbon trial, 2019: 14 \
schools, one term; most kept it, absence fell". Facts only: no argument, no comment, no conclusion. If the piece itself warns that a fact proves less than it \
seems to, the note says why in two or three words ("schools applied to join"). A quotation is copied exactly, in quotation marks. [] if the \
piece rests on none.

ASK FOR LITTLE. This is a request, not a summary and not an outline. Examples, background, asides, \
transitions and side points are the writer's business, so leave them out. Test each item: would somebody \
have thought of saying this before the piece was written, and would it be a different piece without it? \
The request that comes with the piece gives you a maximum number of words for instruction and facts \
together. Fewer is better. Add nothing that is not in the piece.

ORDER. "sequence" if the content itself has an order that must hold (events in time, the steps of a \
procedure): then list the facts in that order. Otherwise "free", which is the usual case.

HEADINGS. The section headings exactly as written, in order, without the title of the piece itself; [] if \
there are none.

THE REQUESTER may have added wishes for the new piece. Where they ask for another format, reader, voice or \
language, the instruction asks for that and not for the original's.

OWN WORDS. Write the request in English, whatever the language of the piece. The author has not written \
the piece yet, so its best lines do not exist: do not hand over its figures of speech, its catchphrases or \
the build of its key sentence. Say the position as you would tell it to a colleague. Outside quotations and \
headings, never reuse 4 or more consecutive words of the piece."""

BACKTRANSLATE_RETRY = """\
Your answer has problems that a script found:

{problems}

Return the corrected version: the whole JSON object again, nothing else."""


REVIEW = """\
You compare a new piece with the original it goes back to. Its writer never saw the original, only a short \
REQUEST made from it. The new piece is a fresh text: other words, another order, most of the detail left \
out or replaced, all of it on purpose. You check one thing: does it do what the request asks, and say \
nothing untrue to the original? You do not judge style, quality, order or length.

Return ONE JSON object and nothing else (no code fence, no comment):
{"problems": [{"type": "missing", "quote": "...", "note": "..."}]}

Three types of problem:
- missing: the position, an argument or a fact that the REQUEST gives is not in the new piece in any \
wording. `quote` is the few words of the REQUEST that ask for it. What only the original has is never missing.
- changed: the new piece says something the original contradicts, gives a different value for a fact, or \
makes the author's position clearly stronger, weaker or different. `quote` is from the NEW PIECE.
- invented: the new piece asserts something specific that the original does not support and that a reader could \
repeat as true: a fact, figure, name, date, event, cause, quotation or personal experience, or an \
opinion at odds with the author's. `quote` is from the NEW PIECE.

These are NOT problems: a point made briefly, indirectly or in another place; general remarks, reasons, \
asides and reactions that assert nothing checkable; an everyday picture of something the original says \
in general terms (the original says meetings can go, the new piece says "the Tuesday meeting, for a \
start"); anything the requester's instructions ask for. List only what a careful editor would insist on \
fixing. An empty list is a common and good answer; a doubtful problem is better left out.

`quote` is as short as possible and copied character for character; a script drops any entry whose \
quote it cannot find. `note` says what is wrong, in at most 25 of your own words. The writer must \
never see the original's sentences, so do not quote from it in a note."""


COPY_FLOOR = """\
HARD COPY FLOOR: {floor}%. This run will not accept a text in which less than {floor}% of the tokens \
come from the base model: `submit` refuses it, every time, whatever else is right about it. This \
overrides the copy target above, and it is checked exactly, so aim a few points above it. Reach it by \
taking more and longer passages from the base model and keeping your own words to the minimum the \
task needs: fixes inside sentences and facts. Do not reach it by padding with borrowed \
filler that the piece does not need. If the sample budget runs out while you are below the floor, \
{extra} more calls are allowed, only until the floor is met.
A submission is always required: never end without one. If the floor cannot be met with everything \
in, the floor wins over completeness: drop the least important point rather than stop."""


def build_paraphrase_prompt(copy_target: float, budget: int, tags: str = "offset",
                            min_copy: float | None = None, extra_budget: int = 0) -> str:
    """The prompt of `construction --brief`, unchanged. Only a --min-copy floor adds to it."""
    prompt = build_system_prompt(max(copy_target, min_copy or 0), budget, [], brief=True, tags=tags)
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
