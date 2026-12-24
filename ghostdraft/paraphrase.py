"""`ghostdraft paraphrase`: take a text apart into a writing task, then construct a new piece from it.

Up to V1 the writer got a brief with every claim, example and qualifier of the source, in the source's
sections, and had to place them all. So many fixed points left the base model little to decide, and
Claude patched in what the draws lacked. Now this mode is a `construction` run with one step before it
and one check after it:

1. extract    one single-turn call (Sonnet by default) works out the task that would have led to the
              source, and sorts its content: a few core points (fixed), optional material (the writer's
              choice), must-keep items the core rests on. Section headings and order are dropped unless
              --keep-headings asks for them or the content is a sequence (a story, a procedure).
              A script checks the result; one retry with the problems listed.
2. construct  the construction loop with its own settings (cli.COPY, BUDGET, EFFORT, TAGS) and prompt,
              plus a page on what is fixed. `sample` refuses prompts that hand the base model the source's
              sentences or the task's notes.
3. review     at `submit`, one call compares the text with the source and returns core points that are
              missing or changed and claims that are invented. The writer repairs them while it still has
              sample calls. After REVIEW_ROUNDS reports the text is accepted, and what was last
              reported is shown at the end of the run.

The writer never sees the source: its wording and order would come back. The source is held in memory
during the run and written to data/source.md only when it ends, so Read/Grep/Glob cannot reach it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from . import account, codex, textsim
from .prompts import EXTRACT, EXTRACT_RETRY, REVIEW, build_paraphrase_prompt
from .splice import Spliced, own_words

DEFAULT_EXTRACT_MODEL = "claude-sonnet-5-5"  # also makes the content check
BRIEF_RUN = 5    # a note sharing this many consecutive words with the source is flagged
PROMPT_RUN = 8   # a sample prompt sharing this many with the source or a note is refused
FINAL_WARN = 6   # check_copy_rate reports a shared run of this length in the assembled text
FINAL_BLOCK = 8  # submit is refused while the text shares a run this long with the source
FLOOR_EXTRA = 10  # with --min-copy: sample calls allowed past --budget while the floor is unmet
WORDS_PER_CORE = 110  # one core point per this many source words, between 4 and 12
REVIEW_ROUNDS = 2  # content checks at submit; the judge is noisy, so it cannot block for ever


def fraction(v: str) -> float:
    """--min-copy accepts 0.8, 80 or 80%."""
    x = float(str(v).strip().rstrip("%"))
    x = x / 100 if x > 1 else x
    if not 0 < x < 1:
        raise argparse.ArgumentTypeError("give a share between 0 and 1, or a percentage such as 80")
    return x


# ---------------------------------------------------------------- brief: extract and check

def core_limit(source: str, headings: int = 0) -> int:
    """`headings`: sections that must be kept, each of which needs a point."""
    return max(4, headings, min(12, round(len(textsim.words(source)) / WORDS_PER_CORE)))


def _json_object(text: str) -> dict:
    """The JSON object in a model reply, tolerating a code fence or a stray line around it."""
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[a:b + 1])


def parse_brief(text: str) -> dict:
    brief = _json_object(text)
    if "units" in brief and "core" not in brief:
        raise ValueError("this brief is from V1, which listed every point as `units`: extract it again")
    for key in ("core", "optional", "must_keep", "headings"):
        if not isinstance(brief.setdefault(key, []), list):
            raise ValueError(f"`{key}` is not a list")
    brief["core"] = [c if isinstance(c, dict) else {"claim": str(c)} for c in brief["core"]]
    for c in brief["core"]:
        c["claim"], c["limits"] = str(c.get("claim") or ""), [str(x) for x in c.get("limits") or []]
    for key in ("optional", "must_keep", "headings"):
        brief[key] = [str(x) for x in brief[key] if x and str(x).strip()]
    return brief


def _content_notes(brief: dict) -> list[str]:
    """The notes that say what the piece says: the base model must not be handed these."""
    out = [str(brief.get("task") or ""), str(brief.get("stance") or "")]
    for c in brief["core"]:
        out += [c["claim"], *c["limits"]]
    return [n for n in out + brief["optional"] if n.strip()]


def check_brief(brief: dict, source: str, keep_headings: bool = False) -> list[str]:
    """Problems a script can see: invented items, notes that echo the source, too many fixed points."""
    problems = []
    for key in ("must_keep", "headings"):
        for k in textsim.missing_items(source, brief[key]):
            problems.append(f"{key} item {k!r} does not occur in the original: copy it exactly, or drop it")
    core = "\n".join(" ".join([c["claim"], *c["limits"]]) for c in brief["core"])
    for k in textsim.missing_items(core, brief["must_keep"]):
        if '"' not in textsim.norm(k):  # a quotation is too long to repeat in a note
            problems.append(f"must_keep item {k!r} is in no core claim: write it into the claim that rests on it, or "
                            "drop it if only optional material uses it")
    form = [str(brief.get(k) or "") for k in ("title", "genre", "audience", "voice", "form")]
    for note in form + _content_notes(brief):
        runs = textsim.shared_ngrams(note, source, BRIEF_RUN, brief["must_keep"] + brief["headings"])
        if runs:
            problems.append(f"note {note!r} reuses the original's wording ({runs[0]!r}): say it in your own words")
    if not str(brief.get("task") or "").strip():
        problems.append("`task` is empty")
    if not brief["core"] or not all(c["claim"].strip() for c in brief["core"]):
        problems.append("`core` is empty, or one of its claims is")
    if len(brief["core"]) > (most := core_limit(source, len(brief["headings"]) if keep_headings else 0)):
        problems.append(f"`core` has {len(brief['core'])} points, and at most {most} are allowed: merge those that "
                        "belong together and move the rest to `optional`")
    if brief.get("order") not in ("free", "sequence"):
        problems.append('`order` must be "free" or "sequence"')
    return problems


async def _ask(model: str, system: str, prompt: str) -> tuple[str, float]:
    """One single-turn call with no tools. Returns the reply text and its API-equivalent cost
    (0 on Codex, which has no per-run price)."""
    if codex.handles(model):
        return await codex.ask(model, system, prompt), 0.0
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, TextBlock, query
    options = ClaudeAgentOptions(
        model=model, effort="medium", system_prompt=system, tools=[], allowed_tools=[], mcp_servers={},
        strict_mcp_config=True, setting_sources=[], skills=[], max_turns=1,
    )
    text, cost = [], 0.0
    async for msg in query(prompt=prompt, options=options):
        if isinstance(msg, AssistantMessage):
            text += [b.text for b in msg.content if isinstance(b, TextBlock)]
        elif isinstance(msg, ResultMessage):
            cost = msg.total_cost_usd or 0.0
    return "".join(text), cost


async def extract(source: str, instructions: str, model: str, keep_headings: bool = False) -> tuple[dict, dict]:
    """Brief from source, checked by script, with one retry. Returns (brief, extract record)."""
    from .cli import log
    prompt = (f"Requester's instructions for the new piece:\n{instructions.strip() or '(none)'}\n\n"
              f"Core points: at most {core_limit(source)}."
              + (" The section headings will be kept: give every section at least one core point (more points than "
                 "that maximum are fine if there are more sections), and list core in the original's order."
                 if keep_headings else "") + "\n\n"
              f"THE ORIGINAL:\n<original>\n{source.strip()}\n</original>")
    record = {"model": model, "attempts": 0, "cost_usd": 0.0, "problems": []}
    reply, brief, problems = "", None, []
    for attempt in range(2):
        ask = prompt if attempt == 0 else (
            prompt + "\n\nYOUR PREVIOUS ANSWER:\n" + reply + "\n\n" +
            EXTRACT_RETRY.format(problems="\n".join(f"- {p}" for p in problems)))
        log(f"extract: {model} {'(retry) ' if attempt else ''}taking the source apart…", dim=True)
        reply, cost = await _ask(model, EXTRACT, ask)
        record["attempts"] += 1
        record["cost_usd"] += cost
        try:
            brief = parse_brief(reply)
        except (ValueError, json.JSONDecodeError) as e:
            problems = [f"the reply is not a valid brief: {e}"]
            brief = None
            continue
        problems = check_brief(brief, source, keep_headings)
        if not problems:
            break
    record["raw_reply"] = reply
    if brief is None or not brief["core"]:
        sys.exit("extract: no usable brief after a retry: " + "; ".join(problems))
    if problems:
        # Invented must-keep items would make submit impossible: drop them. The other problems are kept and
        # recorded; the prompt guard still keeps the source's sentences away from the base model.
        for key in ("must_keep", "headings"):
            bad = set(textsim.missing_items(source, brief[key]))
            brief[key] = [k for k in brief[key] if k not in bad]
        for p in problems:
            log(f"extract: warning: {p}")
        record["problems"] = problems
    return brief, record


# ---------------------------------------------------------------- brief: arrange and render

def arrange(brief: dict, seed: int, keep_headings: bool = False) -> dict:
    """The brief the writer gets. Points are shuffled, so the list does not carry the source's order, unless
    the order is part of the content or the source's headings are kept (they become must-keep items)."""
    rng = random.Random(seed)
    b = {**brief, "core": list(brief["core"]), "optional": list(brief["optional"]), "seed": seed}
    b["headings"] = list(brief["headings"]) if keep_headings else []
    b["order"] = "sequence" if b["headings"] or brief.get("order") == "sequence" else "free"
    b["must_keep"] = list(dict.fromkeys(brief["must_keep"] + b["headings"]))
    if b["order"] == "free":
        rng.shuffle(b["core"])
    rng.shuffle(b["optional"])
    return b


def render_task(brief: dict, instructions: str = "", length: int | None = None) -> str:
    """The writing task. Its first line is what runs/README.md shows for the run."""
    L = [f"Paraphrase task: {brief.get('title') or 'untitled'}", "",
         str(brief.get("task") or "").strip(), ""]
    for k, label in (("language", "Language"), ("genre", "Genre"), ("audience", "Reader"), ("voice", "Voice"),
                     ("stance", "Position"), ("form", "Form")):
        if brief.get(k):
            L.append(f"- **{label}:** {brief[k]}")
    if length:
        L.append(f"- **Length:** about {length} words")
    if instructions.strip():
        L += ["", "The lines above describe the original. Where the requester's instructions ask for something else "
              "(another format, reader, voice or length), the instructions win.",
              "", "## Requester's instructions", "", instructions.strip()]
    if brief["headings"]:
        L += ["", "## Headings, in this order", ""] + [f"- {h}" for h in brief["headings"]]
    L += ["", "## What the piece must say", "",
          "In this order, because it is part of the content:" if brief["order"] == "sequence" else
          "In any order, place and wording. The list is shuffled, so its order means nothing.", ""]
    for c in brief["core"]:
        L.append(f"- {c['claim']}")
        L += [f"  - limit: {x}" for x in c["limits"]]
    if brief["optional"]:
        L += ["", "## Material you may use", "", "All optional. Use what fits and leave the rest.", ""]
        L += [f"- {x}" for x in brief["optional"]]
    if brief["must_keep"]:
        L += ["", "## Must appear exactly as written", ""] + [f"- `{k}`" for k in brief["must_keep"]]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- the content check at submit

def parse_review(reply: str, text: str, source: str, core: list[dict]) -> list[dict]:
    """The reported problems that hold up: a missing point must be one of ours, any other problem must quote
    the text exactly. A note that repeats the source's wording is replaced, since the writer reads it."""
    out = []
    for x in _json_object(reply).get("problems") or []:
        if not isinstance(x, dict) or x.get("type") not in ("missing", "changed", "invented"):
            continue
        k, quote = x.get("point"), str(x.get("quote") or "").strip()
        claim = core[k - 1]["claim"] if isinstance(k, int) and 1 <= k <= len(core) else None
        if (claim is None) if x["type"] == "missing" else (
                not quote or textsim.norm(quote) not in textsim.norm(text)):
            continue
        note = str(x.get("note") or "").strip()
        known = [quote, *(c["claim"] for c in core)]
        if textsim.shared_ngrams(note, source, BRIEF_RUN, known):
            note = "does not match the original"
        out.append({"type": x["type"], "claim": claim, "quote": quote if x["type"] != "missing" else None,
                    "note": note})
    return out


def review_message(problems: list[dict], round_: int, calls_left: int) -> str:
    L = [f"A reader who has the original compared it with your text (report {round_} of {REVIEW_ROUNDS}):"]
    for x in problems:
        L.append(f"- {x['type']}: " + (f"«{x['quote']}»: " if x["quote"] else "")
                 + (f"[point: {x['claim']}] " if x["claim"] else "") + x["note"])
    L.append(f"You have {calls_left} sample calls left. Repair by drawing again: go back to the last sound "
             "sentence before the problem and let the base model continue from there. Fix by hand only a name, a "
             "number or a word or two; cut an invention that nothing depends on. Then submit again."
             if calls_left else
             "The sample calls are used up: cut what is wrong, or correct it in as few words as you can, and submit again.")
    return "\n".join(L)


# ---------------------------------------------------------------- the run

def paraphrase_checks(text: str, source: str, keep: list[str]) -> dict:
    """What report.py and meta.json show about a paraphrase: fidelity to the content, distance from the form."""
    n, run = textsim.longest_shared_run(text, source, keep)
    return {"must_keep_missing": textsim.missing_items(text, keep), "longest_shared_run": n,
            "longest_shared_run_text": run, "plan": textsim.plan_similarity(text, source)}


async def paraphrase(args: argparse.Namespace) -> None:
    from . import cli
    out = cli.out_path(args.out)
    source = Path(args.source).read_text(encoding="utf-8")
    source_words = len(textsim.words(source))
    length = args.length or max(round(source_words, -1), 10)
    instructions = (Path(args.instructions_file).read_text(encoding="utf-8") if args.instructions_file
                    else args.instructions or "")
    args.model = cli.resolve_model(args.model, args.backend)
    args.extract_model = args.extract_model or (args.model if codex.handles(args.model) else DEFAULT_EXTRACT_MODEL)
    cli.subscription_login(args.model)
    if not args.brief_only:  # that needs no GPU
        account.require_credit()

    if args.from_brief:
        try:
            raw = parse_brief(Path(args.from_brief).read_text(encoding="utf-8"))
        except ValueError as e:
            sys.exit(f"--from-brief: {e}")
        problems = check_brief(raw, source, args.keep_headings)
        for p in problems:
            cli.log(f"brief: warning: {p}")
        record = {"model": None, "from_file": str(args.from_brief), "attempts": 0, "cost_usd": 0.0,
                  "problems": problems}
    else:
        raw, record = await extract(source, instructions, args.extract_model, args.keep_headings)
    if args.brief_only:
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        cli.save_out(out, json.dumps(raw, indent=2, ensure_ascii=False))
        spent = "" if codex.handles(args.extract_model) else f"brief cost ${record['cost_usd']:.2f} API-equivalent. "
        cli.log(f"\n{spent}Check it, then run:\n"
                f"  ghostdraft paraphrase {args.source} --from-brief BRIEF.json")
        return

    seed = args.seed if args.seed is not None else random.randrange(10**6)
    brief = arrange(raw, seed, args.keep_headings)
    keep, core = brief["must_keep"], brief["core"]
    task = render_task(brief, instructions, length)
    run_dir = cli.new_run_dir(task)
    (run_dir / cli.report.DATA / "brief.json").write_text(
        json.dumps({"brief": brief, "extract": record}, indent=2, ensure_ascii=False), encoding="utf-8")
    notes, title = _content_notes(brief), str(brief.get("title") or "")

    def check_prompt(p: str) -> str | None:
        if textsim.shared_ngrams(p, source, PROMPT_RUN, keep):
            return (f"repeats a run of {PROMPT_RUN}+ words of the original piece. The base model must not be "
                    "handed the original's sentences; write the frame in fresh words.")
        for note in notes:
            if runs := textsim.shared_ngrams(p, note, PROMPT_RUN, [*keep, title]):
                return (f"repeats a note from the task («{runs[0]}»). The base model would imitate its wording. Hand "
                        "it a page (title, opening, the text so far) and only bare names or numbers from the notes.")
        return None

    def check_text(sp: Spliced) -> list[str]:
        out = []
        missing = textsim.missing_items(sp.text, keep)
        out.append("must-keep items missing: " + ", ".join(repr(m) for m in missing) if missing
                   else "must-keep items: all present")
        n, run = textsim.longest_shared_run(sp.text, source, keep)
        if n >= FINAL_WARN:
            out.append(f"the text shares a run of {n} words with the original («{run}»): reword it"
                       + (" (submit refuses this)" if n >= FINAL_BLOCK else ""))
        own = own_words(sp, frozenset({1}))
        if own["longest_run"]:
            out.append(f"your longest unbroken stretch of own words: {own['longest_run']} words "
                       f"(«{own['longest_run_text']}»)")
        if own["worst_paragraph"]:
            out.append(f"your largest share of one paragraph: {own['worst_paragraph']:.0%} "
                       f"(«{own['worst_paragraph_text']}…»)")
        return out

    waived: list[str] = []
    reviews: list[dict] = []

    def block_submit(text: str, spent: bool) -> str | None:
        missing = textsim.missing_items(text, keep)
        if missing and args.min_copy is not None and spent:
            # With a copy floor and no sample calls left, the floor outranks completeness: record, don't block.
            waived[:] = missing
        elif missing:
            return ("these must-keep items are missing (write them exactly as listed): "
                    + ", ".join(repr(m) for m in missing))
        n, run = textsim.longest_shared_run(text, source, keep)
        if n >= FINAL_BLOCK:
            return (f"the text repeats {n} consecutive words of the original («{run}»). Replace that passage with "
                    "base-model wording or rebuild the sentence.")
        return None

    async def review(text: str, calls_left: int) -> str | None:
        if len(reviews) >= REVIEW_ROUNDS:
            return None
        cli.log(f"  content check {len(reviews) + 1} of {REVIEW_ROUNDS}: {args.extract_model}", dim=True)
        rec = {"problems": [], "cost_usd": 0.0}
        reviews.append(rec)
        points = "\n".join(f"{i}. {c['claim']}" + "".join(f" [limit: {x}]" for x in c["limits"])
                           for i, c in enumerate(core, 1))
        try:
            reply, rec["cost_usd"] = await _ask(args.extract_model, REVIEW, (
                f"Requester's instructions for the new piece:\n{instructions.strip() or '(none)'}\n\n"
                f"CORE POINTS:\n{points}\n\nTHE ORIGINAL:\n<original>\n{source.strip()}\n</original>\n\n"
                f"THE NEW PIECE:\n<new>\n{text.strip()}\n</new>"))
            rec["problems"] = parse_review(reply, text, source, core)
        except Exception as e:  # noqa: BLE001 - a failed check must not cost the user the finished text
            rec["error"] = f"check failed: {type(e).__name__}: {e}"
            cli.log(f"  content {rec['error']}")
            return None
        cli.log(f"  content check: {len(rec['problems'])} problem(s)", dim=True)
        return review_message(rec["problems"], len(reviews), calls_left) if rec["problems"] else None

    def on_finish(meta: dict, sp) -> None:
        (run_dir / cli.report.DATA / "source.md").write_text(source, encoding="utf-8")
        checks = sum(r["cost_usd"] for r in reviews)
        meta["extract_cost_usd"], meta["review_cost_usd"] = round(record["cost_usd"], 4), round(checks, 4)
        meta["total_cost_usd"] = None if codex.handles(args.model) else round(
            (meta.get("api_equivalent_cost_usd") or 0) + record["cost_usd"] + checks, 4)
        meta["reviews"] = reviews
        if sp is not None:
            meta["paraphrase"] = paraphrase_checks(sp.text, source, keep)
        if args.min_copy is not None:
            meta["must_keep_waived"] = list(waived) if sp is not None else []

    await cli.orchestrate(cli.Job(
        run_dir=run_dir, task=task,
        system_prompt=build_paraphrase_prompt(
            args.copy, args.budget, args.tags, args.min_copy, FLOOR_EXTRA,
            prompt_run=PROMPT_RUN, final_block=FINAL_BLOCK, rounds=REVIEW_ROUNDS),
        model=args.model, effort=args.effort, budget=args.budget, copy=args.copy, tags=args.tags,
        verbose=args.verbose, show=args.show, exclude=frozenset({1}),
        temperature=args.temperature, top_p=args.top_p, min_p=args.min_p,
        meta={"mode": "paraphrase", "brief": True, "source_file": Path(args.source).name,
              "source_words": source_words, "extract_model": record["model"], "review_model": args.extract_model,
              "shuffle_seed": seed, "core_points": len(core), "optional_points": len(brief["optional"]),
              "order": brief["order"], "must_keep": len(keep), "length_target": length},
        check_prompt=check_prompt, check_text=check_text, block_submit=block_submit, review=review,
        on_finish=on_finish, min_copy=args.min_copy,
        extra_budget=FLOOR_EXTRA if args.min_copy is not None else 0, out=out,
    ))
    last = reviews[-1] if reviews else {"error": "no content check ran"}
    if last.get("error"):
        cli.log(f"meaning: NOT checked against the source ({last['error']})")
    elif not last["problems"]:
        cli.log("meaning: checked against the source, nothing missing, changed or invented was found")
    else:  # the last allowed report: the writer revised after it, and that revision was not checked again
        cli.log("meaning: the last check found these. The text was revised afterwards but not checked again, so look:")
        for x in last["problems"]:
            cli.log(f"  - {x['type']}: {x['note']}" + (f" [{x['claim']}]" if x["claim"] else "")
                    + (f" «{x['quote']}»" if x["quote"] else ""))


def add_parser(sub) -> None:
    import asyncio
    from . import cli
    p = sub.add_parser("paraphrase", help="take a text apart into a writing task and construct a new piece from it")
    p.add_argument("source", help="file holding the text to paraphrase")
    p.add_argument("-o", "--out", help="also save the result to this file (never overwrites)")
    p.add_argument("-i", "--instructions", help="requester's instructions (format, voice, language, banned words…)")
    p.add_argument("--instructions-file", help="read the instructions from a file")
    p.add_argument("--length", type=int, help="target length in words (default: about the source's)")
    p.add_argument("--keep-headings", action="store_true",
                   help="keep the source's section headings and the order of its points (default: both are free)")
    p.add_argument("--copy", type=float, default=cli.COPY,
                   help=f"target share of tokens from the base model (default {cli.COPY})")
    p.add_argument("--min-copy", type=fraction, metavar="SHARE",
                   help="hard floor on the base model's share, e.g. 80 or 0.8: submit refuses anything below it, "
                        f"and up to {FLOOR_EXTRA} extra sample calls are allowed while it is unmet (default: none)")
    cli.add_loop_args(p)
    p.add_argument("--extract-model", help="reads the source: takes it apart and checks the result "
                                           "(default: Sonnet on claude, the planner's model on codex)")
    p.add_argument("--seed", type=int, help="shuffle seed (default: random, recorded in meta.json)")
    p.add_argument("--brief-only", action="store_true",
                   help="extract and print the brief as JSON, then stop (no GPU)")
    p.add_argument("--from-brief", help="use a brief saved with --brief-only instead of extracting again")
    p.set_defaults(fn=lambda a: asyncio.run(paraphrase(a)))
