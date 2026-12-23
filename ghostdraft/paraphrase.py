"""`ghostdraft paraphrase`: rewrite a text so that its content survives and its sentence plan does not.

Rewording a text sentence by sentence keeps the source's discourse plan, so the result is the same
piece with the words swapped. This mode never lets the orchestrator see the source:

1. extract  one single-turn call (Sonnet by default) turns the source into a brief: sections,
            argument units (claim + its own support and limits), stance, voice, must-keep items.
            A script checks it: must-keep items really occur in the source, and no note reuses a
            run of 5+ words from it. One retry with the problems listed.
2. shuffle  units are shuffled inside each section and renumbered, so neither the list order nor
            the numbering carries the source's order. Logical dependencies ("after") are kept.
3. write    the usual orchestrator works from the brief alone, growing one document a paragraph at a
            time (continuation; per-point draws stitched together carried Claude's
            sentence plan and left 61% of run 20261212-201633 in Claude's words). Claim, stance, facts
            and must-keep items are fixed; supporting details may be merged or dropped. `sample` takes
            up to 4 alternative prompts per call and refuses any carrying an 8-word run of the source.
            check_copy_rate lists missing must-keep items and the longest run shared with the
            source; submit is refused while a must-keep item is missing.

The source is held in memory during the run and written to data/source.md only when it ends, so
the orchestrator's Read/Grep/Glob cannot reach it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from . import codex, textsim
from .prompts import EXTRACT, EXTRACT_RETRY, build_paraphrase_prompt

DEFAULT_EXTRACT_MODEL = "claude-sonnet-5-5"
BRIEF_RUN = 5    # a note sharing this many consecutive words with the source is flagged
PROMPT_RUN = 8   # a sample prompt sharing this many is refused
FINAL_WARN = 6   # check_copy_rate reports a shared run of this length in the assembled text
FINAL_BLOCK = 8  # submit is refused while the text shares a run this long with the source
FLOOR_EXTRA = 10  # with --min-copy: sample calls allowed past --budget while the floor is unmet

# --youtube: a spoken narration script for a creator who films themselves.
YOUTUBE_FREEDOM = "hook"  # the default may change: hook | cta | loose
YOUTUBE_COPY = 0.60       # lower than for prose: Claude gets room for the opening and the spoken turns
SPOKEN_WPM = 150          # --minutes → words, at a creator's on-camera pace


def fraction(v: str) -> float:
    """--min-copy accepts 0.8, 80 or 80%."""
    x = float(str(v).strip().rstrip("%"))
    x = x / 100 if x > 1 else x
    if not 0 < x < 1:
        raise argparse.ArgumentTypeError("give a share between 0 and 1, or a percentage such as 80")
    return x


# ---------------------------------------------------------------- brief: extract and check

def parse_brief(text: str) -> dict:
    """The JSON object in a model reply, tolerating a code fence or a stray line around it."""
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        raise ValueError("no JSON object in the reply")
    brief = json.loads(text[a:b + 1])
    for key in ("sections", "units", "must_keep"):
        if not isinstance(brief.get(key), list):
            raise ValueError(f"`{key}` missing or not a list")
    if not brief["sections"]:
        brief["sections"] = [{"heading": None, "role": "the whole piece"}]
    return brief


def _notes(brief: dict) -> list[str]:
    """Every free-text note in the brief (not the must-keep items, which are verbatim by design)."""
    out = [str(brief.get(k) or "") for k in ("title", "genre", "audience", "voice", "stance")]
    out += [str(s.get("role") or "") for s in brief["sections"]]
    for u in brief["units"]:
        out.append(str(u.get("claim") or ""))
        out += [str(x) for x in (u.get("support") or []) + (u.get("qualifiers") or [])]
    return [n for n in out if n.strip()]


def check_brief(brief: dict, source: str) -> list[str]:
    """Problems a script can see: invented must-keep items, notes that echo the source, bad indices."""
    problems = []
    keep = [str(k) for k in brief["must_keep"]]
    for k in textsim.missing_items(source, keep):
        problems.append(f"must_keep item {k!r} does not occur in the original: copy it exactly, or drop it")
    for note in _notes(brief):
        runs = textsim.shared_ngrams(note, source, BRIEF_RUN, keep)
        if runs:
            problems.append(f"note {note!r} reuses the original's wording ({runs[0]!r}): say it in your own words")
    n_sec, n_units = len(brief["sections"]), len(brief["units"])
    if not n_units:
        problems.append("`units` is empty")
    for i, u in enumerate(brief["units"]):
        if not isinstance(u.get("section"), int) or not 0 <= u["section"] < n_sec:
            problems.append(f"unit {i}: `section` must be an index from 0 to {n_sec - 1}")
        if any(not isinstance(j, int) or not 0 <= j < n_units or j == i for j in u.get("after") or []):
            problems.append(f"unit {i}: `after` must list other units' indices (0 to {n_units - 1})")
    for s in range(n_sec):
        # Dependencies chained through a section rebuild the source's order: allow them on at most half.
        idx = [i for i, u in enumerate(brief["units"]) if u.get("section") == s]
        tied = [i for i in idx if set(brief["units"][i].get("after") or []) & set(idx)]
        if len(idx) >= 3 and len(tied) * 2 > len(idx):
            problems.append(f"section {s}: {len(tied)} of its {len(idx)} units have `after` links ({tied}); keep "
                            "only those that literally cannot be read without the other unit")
    return problems


def unchain(brief: dict) -> list[int]:
    """Clear the `after` links of any section where they tie more than half the units together (they would
    rebuild the source's order). Returns the sections cleared."""
    cleared = []
    for s in range(len(brief["sections"])):
        idx = [i for i, u in enumerate(brief["units"]) if u.get("section") == s]
        tied = [i for i in idx if set(brief["units"][i].get("after") or []) & set(idx)]
        if len(idx) >= 3 and len(tied) * 2 > len(idx):
            for i in idx:
                brief["units"][i]["after"] = []
            cleared.append(s)
    return cleared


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


async def extract(source: str, instructions: str, model: str) -> tuple[dict, dict]:
    """Brief from source, checked by script, with one retry. Returns (brief, extract record)."""
    from .cli import log
    prompt = (f"Requester's instructions for the rewrite:\n{instructions.strip() or '(none)'}\n\n"
              f"THE ORIGINAL:\n<original>\n{source.strip()}\n</original>")
    record = {"model": model, "attempts": 0, "cost_usd": 0.0, "problems": []}
    reply, brief, problems = "", None, []
    for attempt in range(2):
        ask = prompt if attempt == 0 else (
            prompt + "\n\nYOUR PREVIOUS BRIEF:\n" + reply + "\n\n" +
            EXTRACT_RETRY.format(problems="\n".join(f"- {p}" for p in problems)))
        log(f"extract: {model} {'(retry) ' if attempt else ''}reading the source…", dim=True)
        reply, cost = await _ask(model, EXTRACT, ask)
        record["attempts"] += 1
        record["cost_usd"] += cost
        try:
            brief = parse_brief(reply)
        except (ValueError, json.JSONDecodeError) as e:
            problems = [f"the reply is not a valid brief: {e}"]
            brief = None
            continue
        problems = check_brief(brief, source)
        if not problems:
            break
    record["raw_reply"] = reply
    if brief is None:
        sys.exit("extract: no usable brief after a retry: " + "; ".join(problems))
    if problems:
        # Invented must-keep items would make submit impossible: drop them. Echoing notes are kept and
        # recorded; the prompt guard still keeps the source's sentences away from the base model.
        bad = set(textsim.missing_items(source, [str(k) for k in brief["must_keep"]]))
        brief["must_keep"] = [k for k in brief["must_keep"] if k not in bad]
        for sec in unchain(brief):
            log(f"extract: section {sec}: cleared its `after` links (they chained the points into one order)")
        for p in problems:
            log(f"extract: warning: {p}")
        record["problems"] = problems
    return brief, record


# ---------------------------------------------------------------- brief: shuffle and render

def shuffle(brief: dict, seed: int) -> dict:
    """Units shuffled within their section and renumbered P1..Pn in the new order; `after` remapped."""
    rng = random.Random(seed)
    order = []
    for s in range(len(brief["sections"])):
        idx = [i for i, u in enumerate(brief["units"]) if u.get("section") == s]
        rng.shuffle(idx)
        order += idx
    order += [i for i, u in enumerate(brief["units"]) if i not in order]  # any with a bad section index
    new_id = {old: k + 1 for k, old in enumerate(order)}
    units = []
    for old in order:
        u = dict(brief["units"][old])
        u["id"] = f"P{new_id[old]}"
        u["after"] = [f"P{new_id[j]}" for j in u.get("after") or [] if j in new_id]
        units.append(u)
    return {**brief, "units": units, "seed": seed}


def render_brief(brief: dict, instructions: str = "", length: int | None = None, youtube: bool = False) -> str:
    """The task the orchestrator sees. Its first line is what runs/README.md shows for the run."""
    kind = "Narration brief (YouTube)" if youtube else "Paraphrase brief"
    L = [f"{kind}: {brief.get('title') or 'untitled'}", "",
         "Write this piece from the notes below. It exists already; you will not see it, by design.", ""]
    if youtube:
        L.append("- **Output:** a YouTube narration script, said on camera by one creator in their own voice. "
                 "Genre and voice below describe the source: keep its person, register and stance, as speech.")
    for k in ("language", "genre", "audience", "voice", "stance"):
        if brief.get(k):
            L.append(f"- **{k.capitalize()}:** {brief[k]}")
    if length:
        L.append(f"- **Length:** about {length} words"
                 + (f" (about {length / SPOKEN_WPM:.1f} minutes spoken)" if youtube else ""))
    if instructions.strip():
        L += ["", "## Requester's instructions", "", instructions.strip()]
    L += ["", "## Form", ""]
    for i, s in enumerate(brief["sections"]):
        head = f"heading **{s['heading']}** (exactly)" if s.get("heading") else "no heading"
        L.append(f"{i + 1}. {head}: {s.get('role') or ''}")
    L += ["", "## Points", "",
          "The order inside each section is yours: this list is shuffled. Keep every claim, at its strength "
          "(the limits); the supporting details may be merged, shortened or dropped, except the facts in them.", ""]
    for i, s in enumerate(brief["sections"]):
        units = [u for u in brief["units"] if u.get("section") == i]
        if len(brief["sections"]) > 1:
            L += [f"### Section {i + 1}" + (f": {s['heading']}" if s.get("heading") else ""), ""]
        for u in units:
            L.append(f"- **{u['id']}** {u.get('claim', '')}")
            L += [f"  - detail: {x}" for x in u.get("support") or []]
            L += [f"  - limit: {x}" for x in u.get("qualifiers") or []]
            if u.get("after"):
                L.append(f"  - comes after {', '.join(u['after'])}")
        L.append("")
    if brief["must_keep"]:
        L += ["## Must appear exactly as written", ""] + [f"- `{k}`" for k in brief["must_keep"]] + [""]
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
    if args.copy is None:
        args.copy = YOUTUBE_COPY if args.youtube else 0.75
    if args.minutes is not None:
        if not args.youtube:
            sys.exit("--minutes goes with --youtube (use --length for words)")
        args.length = round(args.minutes * SPOKEN_WPM)
    source = Path(args.source).read_text(encoding="utf-8")
    instructions = (Path(args.instructions_file).read_text(encoding="utf-8") if args.instructions_file
                    else args.instructions or "")
    args.model = cli.resolve_model(args.model, args.backend)
    args.extract_model = args.extract_model or (args.model if codex.handles(args.model) else DEFAULT_EXTRACT_MODEL)
    cli.subscription_login(args.model)

    if args.from_brief:
        raw = parse_brief(Path(args.from_brief).read_text(encoding="utf-8"))
        problems = check_brief(raw, source)
        for p in problems:
            cli.log(f"brief: warning: {p}")
        for sec in unchain(raw):
            cli.log(f"brief: section {sec}: cleared its `after` links (they chained the points into one order)")
        record = {"model": None, "from_file": str(args.from_brief), "attempts": 0, "cost_usd": 0.0,
                  "problems": problems}
    else:
        raw, record = await extract(source, instructions, args.extract_model)
    if args.brief_only:
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        cli.save_out(out, json.dumps(raw, indent=2, ensure_ascii=False))
        spent = "" if codex.handles(args.extract_model) else f"brief cost ${record['cost_usd']:.2f} API-equivalent. "
        cli.log(f"\n{spent}Check it, then run:\n"
                f"  ghostdraft paraphrase {args.source} --from-brief BRIEF.json")
        return

    seed = args.seed if args.seed is not None else random.randrange(10**6)
    brief = shuffle(raw, seed)
    keep = [str(k) for k in brief["must_keep"]]
    task = render_brief(brief, instructions, args.length, youtube=args.youtube)
    run_dir = cli.new_run_dir(task)
    (run_dir / cli.report.DATA / "brief.json").write_text(
        json.dumps({"brief": brief, "extract": record}, indent=2, ensure_ascii=False), encoding="utf-8")

    def check_prompt(p: str) -> str | None:
        if textsim.shared_ngrams(p, source, PROMPT_RUN, keep):
            return (f"repeats a run of {PROMPT_RUN}+ words of the original piece. The base model must not be "
                    "handed the original's sentences; write the frame in fresh words.")
        return None

    def check_text(text: str) -> list[str]:
        out = []
        missing = textsim.missing_items(text, keep)
        out.append("must-keep items missing: " + ", ".join(repr(m) for m in missing) if missing
                   else "must-keep items: all present")
        n, run = textsim.longest_shared_run(text, source, keep)
        if n >= FINAL_WARN:
            out.append(f"the text shares a run of {n} words with the original («{run}»): reword it"
                       + (" (submit refuses this)" if n >= FINAL_BLOCK else ""))
        plan = textsim.plan_similarity(text, source)
        if plan["one_to_one"] is not None:
            out.append(f"sentence plan: {plan['pairs']} of the original's {plan['source_sentences']} sentences have a "
                       f"one-to-one counterpart here; order kept {plan['order'] if plan['order'] is not None else '-'} "
                       "(1 = the original's order). Lower is further from the original's form.")
        return out

    waived: list[str] = []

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

    def on_finish(meta: dict, sp) -> None:
        (run_dir / cli.report.DATA / "source.md").write_text(source, encoding="utf-8")
        cost = meta.get("api_equivalent_cost_usd")
        meta["extract_cost_usd"] = round(record["cost_usd"], 4)
        meta["total_cost_usd"] = None if codex.handles(args.model) else round((cost or 0) + record["cost_usd"], 4)
        if sp is not None:
            meta["paraphrase"] = paraphrase_checks(sp.text, source, keep)
        if args.min_copy is not None:
            meta["must_keep_waived"] = list(waived) if sp is not None else []

    await cli.orchestrate(cli.Job(
        run_dir=run_dir, task=task,
        system_prompt=build_paraphrase_prompt(args.copy, args.budget, args.tags, args.min_copy, FLOOR_EXTRA,
                                              freedom=args.freedom if args.youtube else None),
        model=args.model, effort=args.effort, budget=args.budget, copy=args.copy, tags=args.tags,
        verbose=args.verbose, show=args.show, exclude=frozenset({1}), batch=True,
        meta={"mode": "paraphrase", "brief": True, "source_file": Path(args.source).name,
              "source_words": len(textsim.words(source)), "extract_model": record["model"],
              "shuffle_seed": seed, "units": len(brief["units"]), "must_keep": len(keep),
              "length_target": args.length,
              **({"format": "youtube", "freedom": args.freedom} if args.youtube else {})},
        check_prompt=check_prompt, check_text=check_text, block_submit=block_submit, on_finish=on_finish,
        min_copy=args.min_copy, extra_budget=FLOOR_EXTRA if args.min_copy is not None else 0, out=out,
    ))


def add_parser(sub) -> None:
    import asyncio
    p = sub.add_parser("paraphrase", help="rewrite a text from an extracted brief (the source stays hidden)")
    p.add_argument("source", help="file holding the text to paraphrase")
    p.add_argument("-o", "--out", help="also save the result to this file (never overwrites)")
    p.add_argument("-i", "--instructions", help="requester's instructions (language, spelling, banned words…)")
    p.add_argument("--instructions-file", help="read the instructions from a file")
    p.add_argument("--length", type=int, help="target length in words (default: none, the content decides)")
    p.add_argument("--copy", type=float, default=None,
                   help=f"target share of tokens from the base model (default 0.75; {YOUTUBE_COPY:.2f} with --youtube)")
    p.add_argument("--min-copy", type=fraction, metavar="SHARE",
                   help="hard floor on the base model's share, e.g. 80 or 0.8: submit refuses anything below it, "
                        f"and up to {FLOOR_EXTRA} extra sample calls are allowed while it is unmet (default: none)"),
    p.add_argument("--budget", type=int, default=20, help="max sample calls, each up to 4 prompts (default 20)")
    p.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--model", help="the orchestrator (default: Opus on claude, Astra on codex)")
    p.add_argument("--extract-model", help="reads the source (default: Sonnet on claude, the orchestrator on codex)")
    p.add_argument("--backend", choices=["claude", "codex"],
                   help="your Claude login, or your ChatGPT login through Codex "
                        "(default: codex when started from inside Codex, else claude)")
    p.add_argument("--tags", default="quote", choices=["offset", "quote"],
                   help="quote (default here: no locate turns) or offset")
    p.add_argument("--seed", type=int, help="shuffle seed (default: random, recorded in meta.json)")
    p.add_argument("--brief-only", action="store_true",
                   help="extract and print the brief as JSON, then stop (no GPU)")
    p.add_argument("--from-brief", help="use a brief saved with --brief-only instead of extracting again")
    p.add_argument("--youtube", action="store_true",
                   help="output a YouTube narration script, spoken to camera by one creator, in the input's structure")
    p.add_argument("--freedom", default=YOUTUBE_FREEDOM, choices=["hook", "cta", "loose"],
                   help="with --youtube: hook = the opening may preview a later fact and points may be reordered; "
                        "cta = also one closing call to action; loose = also asides and light humour, no new facts "
                        f"(default {YOUTUBE_FREEDOM})")
    p.add_argument("--minutes", type=float, help=f"with --youtube: target length in spoken minutes ({SPOKEN_WPM} wpm)")
    p.add_argument("--show", action="store_true", help="colour the output by source")
    p.add_argument("-v", "--verbose", action="store_true", help="print the orchestrator's notes")
    p.set_defaults(fn=lambda a: asyncio.run(paraphrase(a)))
