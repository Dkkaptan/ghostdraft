"""`ghostdraft paraphrase`: work out the request behind a text, then run `construction` on that request.

1. backtranslate  one single-turn call (Sonnet by default) reads the source and returns the request that would
                  have led to it: an instruction, plus the few facts it rests on. It is capped at a fraction of
                  the source's length. A script checks it; one retry with the problems listed.
2. construct      the same run as `construction`, with the same prompt and settings. The planner is told nothing about a source.
3. check          after the text is printed and saved, one call compares it with the source and tells the user what is
                  changed, added or left out. It never reaches the planner and never changes the text.

The request is kept short on purpose. A request that passes on everything turns into an outline of the source, and the planner
then rebuilds the source from it. That was so in V2, and again on 27 December 2026, when a request without a limit was
tried on five sources: it came out as long as the source and in its order.

The planner never sees the source: its wording and order would come back. The source is held in memory
during the run and written to data/source.md only when it ends, so Read/Grep/Glob cannot reach it.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

from . import account, codex, common, loop, report, textsim
from .prompts import BACKTRANSLATE, BACKTRANSLATE_RETRY, CHECK, build_system_prompt

DEFAULT_EXTRACT_MODEL = "claude-sonnet-5-6"  # also makes the check
BRIEF_RUN = 6    # a request sharing this many consecutive words with the source is flagged
REQUEST_SHARE, REQUEST_MIN, REQUEST_MAX = 0.3, 90, 600  # words of the request, against the source's words
ASK_SHARE = 0.75  # the model is told this share of the limit, because it overshoots any number it is given
HEADING_WORDS = 15  # with --keep-headings: extra words allowed per section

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
    if isinstance(brief.get("brief"), dict):  # a run's own data/brief.json
        brief = brief["brief"]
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
    def digits(x: str) -> str:  # 12.500 in a Turkish source is 12,500 in an English request
        return re.sub(r"[.,]", "", x)

    numbers = {digits(x) for x in re.findall(r"\d+(?:[.,]\d+)*", source)}
    for fact in brief["facts"]:
        if new := [x for x in re.findall(r"\d+(?:[.,]\d+)*", fact) if digits(x) not in numbers]:
            problems.append(f"fact {fact!r} has a number that is not in the original ({', '.join(new)})")
    for note in [brief["instruction"], *brief["facts"]]:
        runs = textsim.shared_ngrams(note, source, BRIEF_RUN, brief["headings"] + quotations(brief, source))
        if runs:
            problems.append(f"{note!r} reuses the original's wording ({runs[0]!r}): say it in your own words")
    if brief.get("order") not in ("free", "sequence"):
        problems.append('`order` must be "free" or "sequence"')
    return problems


async def _ask(model: str, system: str, prompt: str) -> tuple[str, float]:
    """`_call`, with a failed login or a used-up plan as a ModelError."""
    try:
        return await _call(model, system, prompt)
    except Exception as e:  # noqa: BLE001
        raise common.ModelError(f"{model} could not be asked: {e}") from e


async def _call(model: str, system: str, prompt: str) -> tuple[str, float]:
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
    log = common.log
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
            brief = parse_brief(reply)  # if this fails, an earlier usable answer stays
        except (ValueError, json.JSONDecodeError) as e:
            problems = [f"the reply is not a valid brief: {e}"]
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
    if instructions.strip():
        L += ["", "Where the instructions below ask for something else, they win.",
              "", "## Requester's instructions", "", instructions.strip()]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- the run

def paraphrase_checks(text: str, source: str, keep: list[str]) -> dict:
    """What report.py and meta.json show about a paraphrase: fidelity to the content, distance from the form."""
    n, run = textsim.longest_shared_run(text, source, keep)
    return {"must_keep_missing": textsim.missing_items(text, keep), "longest_shared_run": n,
            "longest_shared_run_text": run, "plan": textsim.plan_similarity(text, source)}


async def paraphrase(args: argparse.Namespace) -> None:
    from .cli import loop_settings
    out = common.out_path(args.out)
    # NFC: text from a PDF or a Mac may hold "ş" as two characters, which breaks every comparison
    source = unicodedata.normalize("NFC", Path(args.source).read_text(encoding="utf-8-sig"))
    if not source.strip():
        sys.exit(f"{args.source} is empty.")
    source_words = len(textsim.words(source))
    length = args.length or max(round(source_words, -1), 10)
    instructions = (Path(args.instructions_file).read_text(encoding="utf-8") if args.instructions_file
                    else args.instructions or "")
    args.model = common.resolve_model(args.model, args.backend)
    args.budget = loop.draws(args.budget, args.min_copy)
    args.extract_model = args.extract_model or (args.model if codex.handles(args.model) else DEFAULT_EXTRACT_MODEL)
    common.subscription_login(args.model)
    if not args.brief_only:  # that needs no GPU
        common.load_tokenizer()
        account.require_credit()

    if args.from_brief:
        try:
            raw = parse_brief(Path(args.from_brief).read_text(encoding="utf-8"))
        except ValueError as e:
            sys.exit(f"--from-brief: {e}")
        if not raw["instruction"]:
            sys.exit("--from-brief: this file has no `instruction`, so nothing was started.")
        problems = check_brief(raw, source, args.keep_headings)
        for p in problems:
            common.log(f"brief: warning: {p}")
        record = {"model": None, "from_file": str(args.from_brief), "attempts": 0, "cost_usd": 0.0,
                  "problems": problems}
    else:
        raw, record = await extract(source, instructions, args.extract_model, args.keep_headings)
    if args.brief_only:
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        common.save_out(out, json.dumps(raw, indent=2, ensure_ascii=False))
        spent = "" if codex.handles(args.extract_model) else f"brief cost ${record['cost_usd']:.2f} API-equivalent. "
        common.log(f"\n{spent}Check it, then run:\n"
                f"  ghostdraft paraphrase {args.source} --from-brief BRIEF.json")
        return

    seed = args.seed if args.seed is not None else random.randrange(10**6)
    brief = arrange(raw, seed, args.keep_headings)
    keep = brief["must_keep"]
    task = render_task(brief, instructions, length)
    run_dir = common.new_run_dir(task)
    def on_finish(meta: dict, sp) -> None:
        data = run_dir / report.DATA  # both only now: during the run the planner may read this folder
        (data / "source.md").write_text(source, encoding="utf-8")
        (data / "brief.json").write_text(json.dumps({"brief": brief, "extract": record}, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
        meta["extract_cost_usd"] = round(record["cost_usd"], 4)
        meta["total_cost_usd"] = None if codex.handles(args.model) else round(
            (meta.get("api_equivalent_cost_usd") or 0) + record["cost_usd"], 4)
        if sp is not None:
            meta["paraphrase"] = paraphrase_checks(sp.text, source, keep)

    text = await loop.orchestrate(loop.Job(
        run_dir=run_dir, task=task, system_prompt=build_system_prompt(args.copy, args.budget, min_copy=args.min_copy),
        meta={"mode": "paraphrase", "source_file": Path(args.source).name, "source_words": source_words,
              "extract_model": record["model"], "shuffle_seed": seed, "facts": len(brief["facts"]),
              "request_words": request_words(brief), "order": brief["order"], "must_keep": len(keep),
              "length_target": length},
        on_finish=on_finish, out=out, **loop_settings(args)))
    try:  # the text is already printed and saved: a failed check costs the user nothing
        found, cost = await _ask(args.extract_model, CHECK, (
            f"The user's instructions for the new piece:\n{instructions.strip() or '(none)'}\n\n"
            f"THE ORIGINAL:\n<original>\n{source.strip()}\n</original>\n\nTHE NEW PIECE:\n<new>\n{text.strip()}\n</new>"))
        report.add_check(run_dir, found.strip(), cost)
        common.log("\ncompared with the source:\n" + found.strip())
    except Exception as e:  # noqa: BLE001
        common.log(f"\nNOT compared with the source: {type(e).__name__}: {e}")


def add_parser(sub) -> None:
    import asyncio
    from .cli import add_loop_args
    p = sub.add_parser("paraphrase", help="work out the request behind a text and construct a new piece from it")
    p.add_argument("source", help="file holding the text to paraphrase")
    p.add_argument("-o", "--out", help="also save the result to this file (never overwrites)")
    p.add_argument("-i", "--instructions", help="requester's instructions (format, voice, language, banned words…)")
    p.add_argument("--instructions-file", help="read the instructions from a file")
    p.add_argument("--length", type=int, help="target length in words (default: about the source's)")
    p.add_argument("--keep-headings", action="store_true",
                   help="keep the source's section headings and the order of its points (default: both are free)")
    add_loop_args(p)
    p.add_argument("--extract-model", help="reads the source: works out the request and compares the result "
                                           "(default: Sonnet on claude, the planner's model on codex)")
    p.add_argument("--seed", type=int, help="shuffle seed (default: random, recorded in meta.json)")
    p.add_argument("--brief-only", action="store_true",
                   help="print the request behind the source as JSON, then stop (no GPU)")
    p.add_argument("--from-brief", help="use a request saved with --brief-only instead of working it out again")
    p.set_defaults(fn=lambda a: asyncio.run(paraphrase(a)))
