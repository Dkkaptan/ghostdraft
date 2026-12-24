"""`ghostdraft paraphrase`: work out the request behind a text, then run `construction` on that request.

1. backtranslate  one single-turn call (Sonnet by default) reads the source and returns the request that would
                  have led to it: an instruction, plus the few facts it rests on. It is capped at a fraction of
                  the source's length. A script checks it; one retry with the problems listed.
2. construct      the construction loop with its own settings (cli.COPY, BUDGET, EFFORT, TAGS) and its own
                  prompt. The planner is told nothing about a source, and no rule is added.
3. review         at `submit`, one call compares the text with the source and returns what the request asked
                  for and is missing, and claims that are changed or invented. The planner hears of it only
                  if there is something to repair. After REVIEW_ROUNDS reports the text is accepted, and what was
                  last reported is shown at the end of the run.

Why so little: up to V2 step 1 took the source apart into core points, limits, optional material and must-keep
items. For a 239-word text that made a 355-word task, an outline of the whole piece, and the planner
rebuilt the original's order from it and patched in what the draws lacked.

The planner never sees the source: its wording and order would come back. The source is held in memory
during the run and written to data/source.md only when it ends, so Read/Grep/Glob cannot reach it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from . import account, codex, textsim
from .prompts import BACKTRANSLATE, BACKTRANSLATE_RETRY, REVIEW, build_paraphrase_prompt

DEFAULT_EXTRACT_MODEL = "claude-sonnet-5-5"  # also makes the content check
BRIEF_RUN = 6    # a request sharing this many consecutive words with the source is flagged
FINAL_BLOCK = 8  # submit is refused while the text shares a run this long with the source
FLOOR_EXTRA = 10  # with --min-copy: sample calls allowed past --budget while the floor is unmet
REQUEST_SHARE, REQUEST_MIN, REQUEST_MAX = 0.3, 90, 300  # words of the request, against the source's words
ASK_SHARE = 0.75  # the model is told this share of the limit, because it overshoots any number it is given
HEADING_WORDS = 15  # with --keep-headings: extra words allowed per section
REVIEW_ROUNDS = 2  # content checks at submit; the judge is noisy, so it cannot block for ever


def fraction(v: str) -> float:
    """--min-copy accepts 0.8, 80 or 80%."""
    x = float(str(v).strip().rstrip("%"))
    x = x / 100 if x > 1 else x
    if not 0 < x < 1:
        raise argparse.ArgumentTypeError("give a share between 0 and 1, or a percentage such as 80")
    return x


# ---------------------------------------------------------------- the request: backtranslate and check

def request_limit(source: str, headings: int = 0) -> int:
    """Most words the instruction and facts may have together. `headings`: sections that must be kept."""
    share = round(len(textsim.words(source)) * REQUEST_SHARE)
    return max(REQUEST_MIN, min(REQUEST_MAX, share)) + HEADING_WORDS * headings


def request_words(brief: dict) -> int:
    return len(textsim.words(" ".join([brief["instruction"], *brief["facts"]])))


def _json_object(text: str) -> dict:
    """The JSON object in a model reply, tolerating a code fence or a stray line around it."""
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        raise ValueError("no JSON object in the reply")
    return json.loads(text[a:b + 1])


def parse_brief(text: str) -> dict:
    brief = _json_object(text)
    if "instruction" not in brief and ("core" in brief or "units" in brief):
        raise ValueError("this brief is from an older version, which listed the source's points: extract it again")
    for key in ("facts", "headings"):
        if not isinstance(brief.setdefault(key, []), list):
            raise ValueError(f"`{key}` is not a list")
        brief[key] = [str(x).strip() for x in brief[key] if x and str(x).strip()]
    brief["instruction"] = str(brief.get("instruction") or "").strip()
    return brief


def quotations(brief: dict, source: str) -> list[str]:
    """Direct quotations in the request that are really in the source: repeating these is not echoing it."""
    found = re.findall(r'"([^"]+)"', textsim.norm("\n".join([brief["instruction"], *brief["facts"]])))
    return [q for q in found if q.strip() and not textsim.missing_items(source, [q])]


def check_brief(brief: dict, source: str, keep_headings: bool = False) -> list[str]:
    """Problems a script can see: a request that is too long, echoes the source or holds a made-up number."""
    problems = []
    if not brief["instruction"]:
        problems.append("`instruction` is empty")
    limit = request_limit(source, len(brief["headings"]) if keep_headings else 0)
    if (n := request_words(brief)) > limit:
        problems.append(f"instruction and facts have {n} words together, and at most {round(limit * ASK_SHARE)} are allowed: leave out "
                        "what the writer can do without, instead of squeezing it in")
    for k in textsim.missing_items(source, brief["headings"]):
        problems.append(f"headings item {k!r} does not occur in the original: copy it exactly, or drop it")
    numbers = set(re.findall(r"\d+(?:[.,]\d+)*", source))
    for fact in brief["facts"]:
        if new := [x for x in re.findall(r"\d+(?:[.,]\d+)*", fact) if x not in numbers]:
            problems.append(f"fact {fact!r} has a number that is not in the original ({', '.join(new)}): write numbers "
                            "as the original does")
    for note in [brief["instruction"], *brief["facts"]]:
        runs = textsim.shared_ngrams(note, source, BRIEF_RUN, brief["headings"] + quotations(brief, source))
        if runs:
            problems.append(f"{note!r} reuses the original's wording ({runs[0]!r}): say it in your own words")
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
    """The request behind the source, checked by script, with one retry. Returns (brief, extract record)."""
    from .cli import log
    prompt = (f"Requester's instructions for the new piece:\n{instructions.strip() or '(none)'}\n\n"
              f"Instruction and facts together: at most {round(request_limit(source) * ASK_SHARE)} words."
              + (f" The section headings will be kept: list the facts in the original's order, and use up to "
                 f"{HEADING_WORDS} words more per section so that each one has something to go on."
                 if keep_headings else "") + "\n\n"
              f"THE ORIGINAL:\n<original>\n{source.strip()}\n</original>")
    record = {"model": model, "attempts": 0, "cost_usd": 0.0, "problems": []}
    reply, brief, problems = "", None, []
    for attempt in range(2):
        ask = prompt if attempt == 0 else (
            prompt + "\n\nYOUR PREVIOUS ANSWER:\n" + reply + "\n\n" +
            BACKTRANSLATE_RETRY.format(problems="\n".join(f"- {p}" for p in problems)))
        log(f"extract: {model} {'(retry) ' if attempt else ''}working out the request behind the source…", dim=True)
        reply, cost = await _ask(model, BACKTRANSLATE, ask)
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
    if brief is None or not brief["instruction"]:
        sys.exit("extract: no usable brief after a retry: " + "; ".join(problems))
    if problems:
        # Invented headings would make submit impossible: drop them. The other problems are kept and recorded.
        bad = set(textsim.missing_items(source, brief["headings"]))
        brief["headings"] = [k for k in brief["headings"] if k not in bad]
        for p in problems:
            log(f"extract: warning: {p}")
        record["problems"] = problems
    return brief, record


# ---------------------------------------------------------------- the request: arrange and render

def arrange(brief: dict, seed: int, keep_headings: bool = False) -> dict:
    """The request the writer gets. The facts are shuffled, so the list does not carry the source's order,
    unless the order is part of the content or the source's headings are kept (they become must-keep items)."""
    b = {**brief, "facts": list(brief["facts"]), "seed": seed}
    b["headings"] = list(brief["headings"]) if keep_headings else []
    b["order"] = "sequence" if b["headings"] or brief.get("order") == "sequence" else "free"
    b["must_keep"] = list(dict.fromkeys(b["headings"]))
    if b["order"] == "free":
        random.Random(seed).shuffle(b["facts"])
    return b


def render_task(brief: dict, instructions: str = "", length: int | None = None) -> str:
    """The writing task, in the shape a person's own task for `construction` has. Its first line is what
    runs/README.md shows for the run."""
    L = [brief["instruction"] + (f" About {length} words." if length else "")]
    if brief["facts"]:
        L += ["", "Facts to use, in this order because it is part of the content:" if brief["order"] == "sequence"
              else "Facts to use, in any order:", ""] + [f"- {x}" for x in brief["facts"]]
    L += ["", "Bring in no facts, names, figures or quotations that are not given here."]
    if brief["headings"]:
        L += ["", "Use these headings, exactly and in this order:", ""] + [f"- {h}" for h in brief["headings"]]
    if instructions.strip():  # grade.py finds them by this heading
        L += ["", "Where the instructions below ask for something else, they win.",
              "", "## Requester's instructions", "", instructions.strip()]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- the content check at submit

def parse_review(reply: str, text: str, source: str, request: str) -> list[dict]:
    """The reported problems that hold up: each must quote exactly, a missing item from the request and any
    other problem from the text. A note that repeats the source's wording is replaced, since the writer reads it."""
    out = []
    for x in _json_object(reply).get("problems") or []:
        if not isinstance(x, dict) or x.get("type") not in ("missing", "changed", "invented"):
            continue
        quote = str(x.get("quote") or "").strip()
        if not quote or textsim.norm(quote) not in textsim.norm(request if x["type"] == "missing" else text):
            continue
        note = str(x.get("note") or "").strip()
        if textsim.shared_ngrams(note, source, BRIEF_RUN, [quote]):
            note = "does not match the original"
        out.append({"type": x["type"], "quote": quote, "note": note})
    return out


def review_message(problems: list[dict], round_: int, calls_left: int) -> str:
    L = [f"A fact-checker compared your text with the task and with the author's own material (report {round_} of "
         f"{REVIEW_ROUNDS}):"]
    for x in problems:
        where = "missing, though the task gives it" if x["type"] == "missing" else x["type"]
        L.append(f"- {where}: «{x['quote']}»: {x['note']}")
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
    keep, quoted = brief["must_keep"], quotations(brief, source)
    task = render_task(brief, instructions, length)
    run_dir = cli.new_run_dir(task)
    (run_dir / cli.report.DATA / "brief.json").write_text(
        json.dumps({"brief": brief, "extract": record}, indent=2, ensure_ascii=False), encoding="utf-8")

    # What the check may call missing: not the requester's own wishes, which it judges separately
    request = "\n".join([brief["instruction"], *brief["facts"]])
    waived: list[str] = []
    reviews: list[dict] = []

    def block_submit(text: str, spent: bool) -> str | None:
        missing = textsim.missing_items(text, keep)
        if missing and args.min_copy is not None and spent:
            # With a copy floor and no sample calls left, the floor outranks completeness: record, don't block.
            waived[:] = missing
        elif missing:
            return ("these headings are missing (write them exactly as listed): "
                    + ", ".join(repr(m) for m in missing))
        n, run = textsim.longest_shared_run(text, source, keep + quoted)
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
        try:
            reply, rec["cost_usd"] = await _ask(args.extract_model, REVIEW, (
                f"Requester's instructions for the new piece:\n{instructions.strip() or '(none)'}\n\n"
                f"THE REQUEST:\n<request>\n{request}\n</request>\n\nTHE ORIGINAL:\n<original>\n{source.strip()}\n</original>\n\n"
                f"THE NEW PIECE:\n<new>\n{text.strip()}\n</new>"))
            rec["problems"] = parse_review(reply, text, source, request)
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
            args.copy, args.budget, args.tags, args.min_copy, FLOOR_EXTRA),
        model=args.model, effort=args.effort, budget=args.budget, copy=args.copy, tags=args.tags,
        verbose=args.verbose, show=args.show, exclude=frozenset({1}),
        temperature=args.temperature, top_p=args.top_p, min_p=args.min_p,
        meta={"mode": "paraphrase", "brief": True, "source_file": Path(args.source).name,
              "source_words": source_words, "extract_model": record["model"], "review_model": args.extract_model,
              "shuffle_seed": seed, "facts": len(brief["facts"]), "request_words": request_words(brief),
              "order": brief["order"], "must_keep": len(keep), "length_target": length},
        block_submit=block_submit, review=review,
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
            cli.log(f"  - {x['type']}: {x['note']} «{x['quote']}»")


def add_parser(sub) -> None:
    import asyncio
    from . import cli
    p = sub.add_parser("paraphrase", help="work out the request behind a text and construct a new piece from it")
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
    p.add_argument("--extract-model", help="reads the source: works out the request and checks the result "
                                           "(default: Sonnet on claude, the planner's model on codex)")
    p.add_argument("--seed", type=int, help="shuffle seed (default: random, recorded in meta.json)")
    p.add_argument("--brief-only", action="store_true",
                   help="print the request behind the source as JSON, then stop (no GPU)")
    p.add_argument("--from-brief", help="use a request saved with --brief-only instead of working it out again")
    p.set_defaults(fn=lambda a: asyncio.run(paraphrase(a)))
