"""System prompts: the orchestrator, brief extraction, and the paraphrase and narration modes."""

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
You turn a finished piece of writing into a content brief. Another writer will write the piece \
again from your brief alone, without ever seeing the original, so the brief must carry everything \
the piece says and argues, and nothing of how it is worded or in what order it is told.

Return ONE JSON object and nothing else (no code fence, no comment):
{
  "title": "a label for the piece, at most 8 words, in your own words",
  "language": "the language the piece is written in",
  "genre": "what kind of text it is and where it would appear",
  "audience": "who it is written for",
  "voice": "grammatical person and register, e.g. first person, informal, a student",
  "stance": "the author's overall position and how firmly it is held",
  "sections": [{"heading": "the section's heading exactly as written, or null", "role": "what the section does"}],
  "units": [{"section": 0, "claim": "...", "support": ["..."], "qualifiers": ["..."], "after": [2]}],
  "must_keep": ["..."]
}

UNITS. A unit is one point the author makes, together with what holds it up (reason, evidence, \
example, comparison) and whatever limits it (hedge, concession, condition). Keep a claim and its \
own reasons and limits in the same unit: separated, the reasoning is lost. "X, but Y" is one unit \
when Y qualifies X. `section` is the 0-based index of the section the point belongs to. `after` \
lists the 0-based indices of units this one literally cannot be read without, because it names or \
answers them ("the reverse of that effect"). Use it rarely: most units have none. A general claim \
before its example, or a reservation after a verdict, is NOT a dependency (a writer may open with \
the example or the reservation), and neither is the order they happened to be told in.

COVERAGE. Every claim, example, number, name, opinion and qualifier in the piece must be in some \
unit, with the same strength (a "mostly" stays "mostly", an "I think" stays the author's opinion, \
marked as such). Add nothing: no background, no interpretation, no conclusion the author did not draw.

NOTES, NOT SENTENCES. Write every field as a terse note in your own words, at most 15 words per \
item. Never reuse a run of 4 or more consecutive words from the original, except inside must_keep \
items.

MUST KEEP. List what must appear verbatim in the rewrite: proper names, titles, dates, numbers, \
direct quotations (with their quotation marks), terms the piece introduces or defines, section \
headings, and anything the requester's instructions protect. Copy each one character for character \
from the original, and keep each as short as possible (a name, not the sentence around it)."""

EXTRACT_RETRY = """\
Your brief has problems that a script found:

{problems}

Return the corrected brief: the whole JSON object again, nothing else."""


PARAPHRASE = """\
THIS TASK IS A PARAPHRASE FROM NOTES. The task is a brief extracted from an existing piece: its \
sections, its points (each a claim with its support and limits), the author's stance and voice, and \
items that must appear word for word. You will not see the original; that is deliberate. The piece \
must read as a person's fresh take on the same content, not as the original reworded.

WHAT MUST SURVIVE, AND WHAT MAY NOT. Keep every point's claim, the author's stance and how firmly \
each opinion is held, every fact the brief gives (names, places, dates, numbers) and every must-keep \
item, exactly as listed (headings too). Supporting details are flexible: they may be merged, \
shortened, or dropped when the draft makes the point another way. The base model may add colour (an \
aside, an everyday image, a reaction) as long as it asserts no new fact and does not shift the \
author's position. Cut anything that claims a fact, name, number or quotation not in the brief.

HOW TO DRAW. Build ONE document and grow it in order, the way the base model writes best:
* Pick a frame where this piece would really appear (a letter to the editor, a blog post, a column, \
a newsletter), with the writer's rough notes at the top as such pages sometimes have them ("I jotted \
these down before writing"). Put the brief's points there as short, plain notes, the facts included, \
so the model has them; then the section heading, then the text accepted so far.
* Ask for one paragraph's worth (about 120 to 200 tokens) and several candidates (n=4 to 8). The \
model holds a paragraph together and drifts after that, so keep the draws short and continue from \
what you accept.
* Take the candidate that moves the piece forward with a point still missing, in whatever order it \
chose, and keep as much of it whole as works: whole sentences and paragraphs, not fragments. Fix \
facts by splitting a span. Cut where it drifts, append the kept text to the document, and draw the \
next paragraph from there.
* Several prompts in one call are for alternatives to the same next paragraph (different frames, or \
the same document with different last sentences), not for different points: a piece built from \
separate per-point draws carries your sentence plan, not a fresh one.
* Never make the base model a rewriter: no "Original: / Rewritten:" pairs, no note-to-sentence or \
translation pairs.

YOUR OWN WORDS ARE THE RISK HERE. The original was written by a model like you, so from these notes \
you will tend to write its sentences back almost word for word, in its order. Keep your own words to \
connective tissue and fixes. Your notes are your words too: where the model repeats 6 or more words \
of your prompt, that stretch counts as yours. `check_copy_rate` shows the copy rate, how closely the \
draft follows the original's sentences and order, and missing must-keep items; `submit` refuses a \
text that is missing a must-keep item or repeats 8 or more consecutive words of the original."""


COPY_FLOOR = """\
HARD COPY FLOOR: {floor}%. This run will not accept a text in which less than {floor}% of the tokens \
come from the base model: `submit` refuses it, every time, whatever else is right about it. This \
overrides the copy target above, and it is checked exactly, so aim a few points above it. Reach it by \
taking more and longer passages from the base model and keeping your own words to the minimum the \
brief needs: fixes inside sentences, facts, must-keep items. Do not reach it by padding with borrowed \
filler that the piece does not need. If the sample budget runs out while you are below the floor, \
{extra} more calls are allowed, only until the floor is met.
A submission is always required: never end without one. If the floor cannot be met with everything \
in, the floor wins over completeness: drop supporting details, then the least important point, \
rather than stop. Once the sample calls are used up, a missing must-keep item no longer blocks \
`submit` (it is recorded instead); the floor and the 8-word rule still do."""


def build_paraphrase_prompt(copy_target: float, budget: int, tags: str = "quote",
                            min_copy: float | None = None, extra_budget: int = 0,
                            freedom: str | None = None) -> str:
    """`freedom` set (hook, cta or loose) makes it a YouTube narration run."""
    submit = SUBMIT_QUOTE if tags == "quote" else SUBMIT_OFFSET
    target = max(copy_target, min_copy or 0)
    prompt = (TASK + "\n" + ORCHESTRATION.format(pct=round(target * 100), budget=budget,
                                                 sources=SOURCES_BRIEF, submit=submit)
              + "\n\n" + PARAPHRASE)
    if freedom is not None:
        prompt += "\n\n" + NARRATION.format(freedom=FREEDOM[freedom], frame=NARRATION_FRAME)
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


# ---------------------------------------------------------------- ghostdraft paraphrase --youtube

NARRATION = """\
THIS PARAPHRASE IS A YOUTUBE NARRATION. One creator says it on camera, in their own voice, to explain \
a topic or tell a story. It is heard once, at speaking pace, never read. Everything above still holds \
(what must survive, how to draw, your own words as the risk); this adds how it must sound.

SPOKEN, NOT WRITTEN. Sentences a person can say in one breath and a listener follows first time: mostly \
short and medium, contractions, plain words, the odd fragment. Nothing that only works on a page: no \
parentheses, footnotes, bullet lists, "see above", "the following". Keep the input's structure: the same \
sections in the same order, its section headings as plain lines if it has them (labels for the creator, \
not read aloud), plain paragraphs if it has none.

THE FIRST 30 SECONDS (about the first 75 words) decide whether a viewer stays. Open inside the topic: \
the most striking fact, stake or question in the brief, within the first two sentences. No greeting, no \
channel or self introduction, no "in this video", no summary of what is coming. Leave the viewer a \
question the video answers later, not in the opening. After that, keep it moving: every paragraph pushes \
the story or the argument on; a spoken turn ("So what happened?") now and then, not in every paragraph. \
End on the source's own conclusion, said plainly, and stop.

{freedom}

DRAWING FOR SPEECH. {frame}"""

NARRATION_FRAME = """\
Spoken text is a different register from the letters and blog posts above, so use a different frame: \
the transcript page of a single-presenter video. A first line such as "Full transcript: explainer, one \
presenter talking straight to camera (no interviews, no other voices)", then "What this video covers:" \
with your notes, then "TRANSCRIPT" and the text accepted so far. A probe of this model (2026-12-14) \
found that with no transcript text yet it wanders (off-topic pages, documentaries with several \
speakers), so seed the opening yourself: write the first sentence or two (the hook), or offer 3 or 4 \
alternative seeds in one call. Once some transcript is there, it continues in a natural spoken voice and \
picks up points from the notes, paragraph by paragraph. It likes to invent speaker labels ("NARRATOR:", \
a person's name and a colon) and quotations from real people: cut both, along with every figure, \
date or detail the brief does not give. Cut what reads as captions or a web page (timestamps, \
"[Music]", view counts, "like and subscribe" unless the freedom allows a call to action)."""

FREEDOM = {
    "hook": "FREEDOM: hook and reorder. The opening may preview a fact or question from anywhere in the piece "
            "(its ending, say) before the body tells it in its place, and the order of points inside a section is "
            "yours, to build suspense. Nothing else changes: no new facts, no jokes or asides beyond the source's "
            "own tone, and no call to action (no like, subscribe or comment line).",
    "cta": "FREEDOM: hook, reorder and one call to action. As with a plain hook (the opening may preview a fact "
           "from anywhere in the piece; the order inside a section is yours), plus one short closing line asking "
           "viewers to subscribe or comment, in the creator's voice; that line may be your own words. No new "
           "facts, no added jokes.",
    "loose": "FREEDOM: loose. The opening may preview a fact from anywhere in the piece and the order inside a "
             "section is yours; the narrator may also add asides, rhetorical questions and light humour where "
             "they suit the voice, and one short closing call to action if it fits. Still no new fact, figure, "
             "name, event or claim: colour only.",
}
