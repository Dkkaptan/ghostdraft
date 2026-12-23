"""Prompts for the `ghostdraft grade` judge."""

GRADE = """\
You check a paraphrase against its original for a grading script. You give NO scores, ratings or \
opinions on overall quality: you return labels, each tied to an exact quote, and the script computes \
the score from them. Be strict and literal; a label you are unsure of is better left out than guessed.

Return ONE JSON object and nothing else (no code fence, no comment):
{
  "claims": [{"claim": "...", "core": true, "verdict": "kept", "quote": "...", "note": "..."}],
  "stance": {"original": "...", "paraphrase": "...", "verdict": "same"},
  "facts": [{"fact": "...", "verdict": "kept", "quote": "...", "note": "..."}],
  "additions": [{"quote": "...", "kind": "elaboration", "note": "..."}],
  "faults": [{"quote": "...", "type": "seam", "note": "..."}]
}

CLAIMS. Go through the original in order and list every point it makes, as a short note in your own \
words. core = true for the piece's claims: what the author asserts, argues or concludes, opinions and \
verdicts included, with the qualifiers that set their strength ("mostly", "on average", "I think"). \
core = false for supporting detail: an illustration, an extra example or reason that a shorter rewrite \
could merge or drop without changing what the piece argues. Verdict for each:
- kept: the paraphrase makes the same point with the same strength, in whatever words.
- weakened: present, but hedged more, narrower or vaguer than the original.
- strengthened: present, but stated more firmly or more broadly than the original.
- distorted: present, but turned into a different point (not its opposite).
- contradicted: the paraphrase says the opposite, or something that cannot be true together with it.
- missing: not in the paraphrase.

STANCE. The author's overall position on the subject and how firmly it is held, in the original and in \
the paraphrase. verdict: same, softer, stronger, or reversed (the paraphrase as a whole argues the other \
side).

FACTS. Every number, date, name, title, direct quotation and defined term in the original. kept: the \
paraphrase gives the same value, in any wording ("two decades" = "twenty years"). altered: it gives a \
different value. missing: absent.

ADDITIONS. Statements in the paraphrase that the original does not support. Do not list rewordings of \
the original's own content. kind:
- connective: framing, transitions or asides with no content of their own ("Here is the thing.").
- elaboration: a plausible detail, example, reason or characterisation the original does not give, \
which fits it and changes none of its points (a "class" setting, an "eastern" section, a livelier \
description).
- minor_claim: an assertion that goes a small step beyond the original (a sharper opinion, a mild \
generalisation, a small detail a reader might take as content) but does not change what the piece \
argues and would not mislead a reader on anything that matters.
- major_claim: an extraordinary invention: a new fact, figure, name, date, event or cause that the \
original does not support and a reader could repeat as true, or a new position that changes what the \
piece argues. Keep this label for inventions a careful editor would have to strike out.

FAULTS. Read the paraphrase as a careful reader reads a finished piece and list every place where that \
reader would stumble. Natural means that such a reader notices nothing wrong; it does not mean polished. \
Plain, informal, uneven or slightly rough prose is not a fault; neither are short sentences, fragments \
used for effect, or a casual register that the voice or the instructions call for. Never list style you \
would merely have written differently. type:
- seam: an abrupt jump in topic or logic, a sentence that does not follow from the one before, a \
reference to something never introduced ("this", "they", "the plan" with nothing to point to), a \
transition that claims a relation that is not there.
- grammar: a grammar, spelling or usage error, a wrong word, a garbled or unfinished sentence.
- voice: a break from the voice the piece has set or was asked for (person, tense, register, addressee), \
or a breach of the requester's instructions.
- junk: material that does not belong in the piece: a URL, signature, byline, posting date, comment \
text, leftover list numbering, stray text in another language, markup.
- repetition: the same idea or the same distinctive phrase given twice to no purpose.
One entry per fault.

QUOTES. Every claim and fact that is not missing, every addition and every fault carries a quote: the \
shortest stretch of the PARAPHRASE (never the original) that shows it, at most one sentence, copied \
character for character. No ellipses, no corrections, no added quotation marks. A script looks each \
quote up in the paraphrase and throws away any entry whose quote it cannot find."""

GRADE_RETRY = """\
The script could not find these quotes in the paraphrase, character for character:
{missing}

Return the whole JSON object again. Correct each of those quotes by copying it exactly from the \
paraphrase, or drop the entry if no stretch of the paraphrase shows it."""


# What the grading judge must not count as an addition, per freedom level.
FREEDOM_ALLOWED = {
    "hook": "an opening that previews a fact or question told again later, and a rebuilt order of points",
    "cta": "an opening that previews a fact told again later, a rebuilt order, and one closing call to action "
           "(subscribe, comment)",
    "loose": "an opening that previews a fact told again later, a rebuilt order, the narrator's asides, "
             "rhetorical questions and light humour that assert no new fact, and one closing call to action",
}

GRADE_YOUTUBE = """\

THIS PARAPHRASE IS A YOUTUBE NARRATION: one creator says it on camera, and it is heard once, not read. \
Judge it as speech.
* The brief allowed {allowed}. List those as connective additions, never as claims or seams.
* Extra fault type `spoken`: a sentence that is hard to say aloud in one go or to follow by ear the first \
time (too long, nested clauses, a parenthesis, a list read out, a device that only works on a page). \
Section headings on a line of their own are labels for the creator, not faults. Speech habits are not \
faults either: telling a story in the present tense ("So he takes it to his bosses"), addressing the \
viewer as "you", short fragments for rhythm, and a spoken turn such as "Why not?".
* Add to the JSON: "opening": {{"verdict": "strong", "quote": "...", "note": "..."}} for the first \
75 or so words (about 30 seconds spoken). strong: within the first two sentences the viewer has a \
concrete stake, a surprising fact or an open question that makes them want the rest. ok: it gets there, \
but slowly or blandly. weak: it opens with a greeting, a self-introduction, "in this video", a summary \
of what is coming or other throat-clearing, and gives no reason to stay by 30 seconds. The quote is \
the opening sentence, copied exactly."""
