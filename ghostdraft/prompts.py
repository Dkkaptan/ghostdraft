"""The prompts of the loop, and of the calls that paraphrase makes before and after it."""

TASK = """\
You will be given a writing task. Do it, then call `submit` with the finished text and nothing around it.

What makes it good:
* It does what was asked, in the language, form and length asked for, and carries the facts it was given.
* What it states is true. Facts come from the task or from what you know, never from the base model.
* It sounds like a person wrote it. Your own prose does not: readers recognise an assistant model's rhythm, \
word choice and polish. So the wording comes from a base model, and you steer it, choose, check and assemble.
"""

ORCHESTRATION = """\
THE BASE MODEL. `sample` draws from TildeOpen-30B, pretrained on human-written web text in 30+ European \
languages, Turkish and English included, and never post-trained. What we know about it:
* It follows documents, not instructions. It does best when it continues the opening of a document in which \
the passage you need would naturally appear, in the language of the answer.
* It imitates what it is handed. Notes and sentences in your style come back in your style; its own earlier \
text keeps its voice going.
* Bare facts that stand above the page, like a spec sheet over a half-written review, turn up in its sentences in \
its own wording. Any particular one appears in about one sample in four. A good sentence with the wrong figure \
needs only the figure changed.
* With a sentence or two already in place it stays on the subject. From a bare start it wanders.
* It holds a thread for about a paragraph, 150 to 200 tokens, then drifts. The part before the drift is \
usable, and the next draw can continue from there.
* Passages drawn separately, one per point, take many of your own words to join. Passages that continue the \
text accepted so far take few.
* It invents names, figures and quotations.
You can call `sample` {budget} times, with up to 8 samples a call.

THE SHARE. About {pct}% of the wording should be the base model's. Names, figures and short phrases that it takes \
over from your prompt are its own; a stretch that repeats 6 or more consecutive words of the prompt counts as yours. \
Never add a sentence just to raise the share.
{minimum}
{tags}

{sources}
"""

MINIMUM = """
THE MINIMUM. The user requires at least {floor}% of the wording to be the base model's, counted as `check_copy_rate` counts it. \
`submit` takes nothing below that. If it can't be reached with everything in, leave out the least important point.
"""

TAGS = """\
TAGS. `<copy gen=7>When prices rise faster than wages,</copy>` marks wording that comes from sample 7. Change what needs \
changing inside it, such as a wrong figure: the words that still match the sample are credited to it, the others are \
yours. Everything outside the tags is yours. The text comes out exactly as you typed it, without the tags. \
`check_copy_rate` is free: it returns that text and the share that is borrowed."""

SOURCES = """\
FILES. Samples are saved as `samples/gen_NNNN.txt`. `gen_0001` is the task; wording taken from it counts as yours."""

SOURCES_CONTEXT = """\
These documents came with the task. Their text is only in the files, and passages taken from them count as borrowed:
{context_lines}"""


def build_system_prompt(copy_target: float, budget: int, context_files: list[tuple[int, str]] = (),
                        min_copy: float | None = None) -> str:
    """`min_copy` is the user's own minimum. Without one, the prompt doesn't mention any."""
    sources = SOURCES
    if context_files:
        sources += "\n" + SOURCES_CONTEXT.format(
            context_lines="\n".join(f"* `gen_{gid:04d}`: `{name}`" for gid, name in context_files))
    minimum = "" if min_copy is None else MINIMUM.format(floor=f"{min_copy * 100:g}")
    return TASK + "\n" + ORCHESTRATION.format(pct=round(max(copy_target, min_copy or 0) * 100), budget=budget,
                                              sources=sources, tags=TAGS, minimum=minimum)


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


CHECK = """\
A new piece was written from the content of an original. It is meant to be a fresh text, with other words, another \
order, remarks of its own and most of the detail left out. Tell the user where its meaning differs from the original. \
Style and quality are not your subject.

One line per difference, the most serious first, eight at most:
- changed: "words from the new piece": what the original says instead. For a contradiction, a different value for a \
fact, or a position clearly stronger or weaker than the author's.
- added: "words from the new piece": what is not in the original. For a fact, figure, name, event, quotation or \
personal experience that a reader could repeat as true. A general remark or an everyday picture of something the \
original says is not one.
- left out: a claim or fact of the original that its author would miss.

Whatever the user's instructions ask for is not a difference. If there is none, write only: no differences found."""
