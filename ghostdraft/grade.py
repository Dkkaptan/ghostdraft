"""`ghostdraft grade`: does a paraphrase still say what its source says, and does it read well?

    Score = 100 × M_meaning × M_fluency  (× M_opening for YouTube narration)

Each M is a multiplier in [0, 1]. They multiply, so a failure on one axis cannot be bought back by the
others. The constants are in PROFILES:

  meaning  a² × stance × 0.75^(contradicted + major inventions) × 0.95^(minor inventions) × 0.9^(fact errors)
           a = mean points over core claims (kept 1, weakened/strengthened 0.6, else 0)
  fluency  max(0.3, 1 − 0.10 × weighted faults per 100 words)
  opening  (youtube only) strong 1 · ok 0.93 · weak 0.8 for the first ~30 seconds

One model call reads the source and the result and returns labels with quotes, never numbers. Every quote
is looked up in the result, one retry fixes quotes it can't find, and entries still not found are left out
of the score. The answer is cached in data/grade.json and the score is recomputed from it on every report,
so changing a constant costs nothing. No GPU. Design notes: docs/ENGINEERING.md.

This module is maintained in this repo by hand; the engine build does not touch it.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from . import textsim

DEFAULT_JUDGE = "claude-sonnet-5-5"
GRADE_FILE = "grade.json"
INDEX_NOTE = "*grade* is the `ghostdraft grade` score of a paraphrase run, 0-100 (meaning and fluency). "

PROFILES: dict[str, dict] = {
    "paraphrase": {
        "claim_points": {"kept": 1.0, "weakened": 0.6, "strengthened": 0.6,
                         "distorted": 0.0, "contradicted": 0.0, "missing": 0.0},
        "meaning_power": 2.0,
        "stance": {"same": 1.0, "softer": 0.85, "stronger": 0.85, "reversed": 0.0},
        "major_factor": 0.75,   # per contradicted claim and per major invention
        "minor_factor": 0.95,   # per minor invented claim (a small step beyond the source)
        "fact_factor": 0.9,     # per fact altered or missing (or must-keep item missing, whichever is more)
        "fault_weights": {"seam": 1.0, "grammar": 1.0, "voice": 1.0, "junk": 1.5, "repetition": 0.5},
        "fluency_slope": 0.10,  # lost per weighted fault per 100 words
        "fluency_floor": 0.3,
        "bands": [(80, "excellent"), (65, "good"), (45, "usable"), (0, "poor")],
    },
}
# Narration is heard, not read: a fault type of its own, and a multiplier for the first ~30 seconds.
PROFILES["youtube"] = {
    **PROFILES["paraphrase"],
    "fault_weights": {**PROFILES["paraphrase"]["fault_weights"], "spoken": 1.0},
    "opening": {"strong": 1.0, "ok": 0.93, "weak": 0.8},
}

CLAIM_VERDICTS = set(PROFILES["paraphrase"]["claim_points"])


# ---------------------------------------------------------------- quotes

_CHARMAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
                          "–": "-", "—": "-", " ": " "})


def _normalized(text: str) -> tuple[str, list[int]]:
    """Text with typographic variants unified, lowercased and whitespace collapsed, plus the index in
    `text` of each normalized character (so a match maps back to the original)."""
    out, idx, prev_ws = [], [], False
    for i, ch in enumerate(text):
        c = ch.translate(_CHARMAP)
        if c.isspace():
            if prev_ws:
                continue
            c, prev_ws = " ", True
        else:
            prev_ws = False
            low = c.lower()
            c = low if len(low) == 1 else c
        out.append(c)
        idx.append(i)
    return "".join(out), idx


def find_quote(text: str, quote: str | None) -> tuple[int, int] | None:
    """(start, end) of `quote` in `text`, ignoring case, typographic quotes/dashes and whitespace runs.
    A quote with an ellipsis matches if its parts occur in order. None if not found."""
    if not quote or not quote.strip():
        return None
    nt, idx = _normalized(text)
    parts = [p.strip(" \"'") for p in re.split(r"\.\.\.|…", quote.strip().strip("\"'"))]
    parts = [_normalized(p)[0].strip() for p in parts if p.strip(" \"'")]
    if not parts:
        return None
    pos, start = 0, None
    for p in parts:
        k = nt.find(p, pos)
        if k == -1:
            return None
        start = k if start is None else start
        pos = k + len(p)
    return idx[start], idx[pos - 1] + 1


# ---------------------------------------------------------------- inputs

@dataclass
class Inputs:
    run_dir: Path
    source: str
    text: str
    instructions: str
    voice: str
    keep: list[str]
    joins: list[tuple[int, int]]  # character ranges between spans of different origin
    fmt: str = "paraphrase"       # or "youtube"
    freedom: str = "hook"


def _task_instructions(task: str) -> str:
    m = re.search(r"^## Requester's instructions\s*\n(.*?)(?=^## |\Z)", task, re.S | re.M)
    return m.group(1).strip() if m else ""


def is_paraphrase(run_dir: Path) -> bool:
    from .report import DATA
    return (run_dir / DATA / "source.md").exists()


def joins_of(sp) -> list[tuple[int, int]]:
    """Where the text switches origin (base-model sample → another sample, base model ↔ Claude). The
    spaces Claude puts between quotes are transparent: two quotes with a space between are one join."""
    spans, off = [], 0
    for s in sp.segments:
        if s.text.strip():
            spans.append((off, off + len(s.text), s.source))
        off += len(s.text)
    return [(a[1], b[0]) for a, b in zip(spans, spans[1:]) if a[2] != b[2]]


def inputs_from_run(run) -> Inputs:
    from .report import DATA
    data = run.dir / DATA
    if run.final is None:
        raise SystemExit(f"{run.dir.name}: nothing was submitted, so there is nothing to grade")
    if not (data / "source.md").exists():
        raise SystemExit(f"{run.dir.name}: no saved source (not a paraphrase run?)")
    brief_p = data / "brief.json"
    brief = json.loads(brief_p.read_text(encoding="utf-8"))["brief"] if brief_p.exists() else {}
    return Inputs(run.dir, (data / "source.md").read_text(encoding="utf-8"), run.final.text,
                  _task_instructions(run.task), str(brief.get("voice") or ""),
                  [str(k) for k in brief.get("must_keep", [])], joins_of(run.final),
                  "youtube" if run.meta.get("format") == "youtube" else "paraphrase",
                  run.meta.get("freedom") or "hook")


# ---------------------------------------------------------------- the judge

def parse_judgment(reply: str) -> dict:
    a, b = reply.find("{"), reply.rfind("}")
    if a == -1 or b <= a:
        raise ValueError("no JSON object in the reply")
    j = json.loads(reply[a:b + 1])
    for key in ("claims", "facts", "additions", "faults"):
        if not isinstance(j.get(key), list):
            j[key] = []
    if not isinstance(j.get("stance"), dict):
        j["stance"] = {"verdict": "same"}
    if not isinstance(j.get("opening"), dict):
        j.pop("opening", None)
    return j


def _quoted_entries(j: dict) -> list[tuple[str, dict]]:
    """Entries that must carry a quote found in the output."""
    out = [("claims", c) for c in j["claims"] if c.get("verdict") != "missing"]
    out += [("facts", f) for f in j["facts"] if f.get("verdict") != "missing"]
    out += [("additions", a) for a in j["additions"]] + [("faults", f) for f in j["faults"]]
    if j.get("opening"):
        out.append(("opening", j["opening"]))
    return out


def verify(j: dict, text: str) -> list[str]:
    """Attach each quote's position (`_at`) and return the quotes not found."""
    missing = []
    for _, e in _quoted_entries(j):
        e["_at"] = find_quote(text, e.get("quote"))
        if e["_at"] is None:
            missing.append(str(e.get("quote")))
    return missing


async def judge(inp: Inputs, model: str) -> dict:
    """One judge call, plus one retry if quotes can't be found. Returns the grade record."""
    from .cli import log
    from .paraphrase import _ask
    from .grade_prompts import FREEDOM_ALLOWED, GRADE, GRADE_RETRY, GRADE_YOUTUBE
    system = GRADE + (GRADE_YOUTUBE.format(allowed=FREEDOM_ALLOWED[inp.freedom]) if inp.fmt == "youtube" else "")
    prompt = (f"Requester's instructions for the paraphrase:\n{inp.instructions or '(none)'}\n\n"
              f"Intended voice: {inp.voice or '(not given: judge against the voice the piece sets)'}\n\n"
              f"THE ORIGINAL:\n<original>\n{inp.source.strip()}\n</original>\n\n"
              f"THE PARAPHRASE:\n<paraphrase>\n{inp.text.strip()}\n</paraphrase>")
    rec = {"model": model, "attempts": 0, "cost_usd": 0.0, "graded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    reply, j, missing = "", None, []
    for attempt in range(2):
        ask = prompt if attempt == 0 else (
            prompt + "\n\nYOUR PREVIOUS ANSWER:\n" + reply + "\n\n" +
            GRADE_RETRY.format(missing="\n".join(f"- {q}" for q in missing)))
        log(f"grade: {inp.run_dir.name}: {model} {'(retry) ' if attempt else ''}judging…", dim=True)
        reply, cost = await _ask(model, system, ask)
        rec["attempts"] += 1
        rec["cost_usd"] = round(rec["cost_usd"] + cost, 4)
        try:
            j = parse_judgment(reply)
        except (ValueError, json.JSONDecodeError) as e:
            j, missing = None, [f"(the reply was not valid JSON: {e})"]
            continue
        missing = verify(j, inp.text)
        if not missing:
            break
    if j is None:
        raise SystemExit(f"grade: {inp.run_dir.name}: the judge gave no usable answer")
    for _, e in _quoted_entries(j):
        e.pop("_at", None)
    rec["judgment"], rec["raw_reply"] = j, reply
    return rec


# ---------------------------------------------------------------- the score

def compute(j: dict, inp: Inputs) -> dict:
    """The score and everything it was made from. Pure: same judgment and inputs → same score."""
    P = PROFILES[inp.fmt]
    text = inp.text
    j = copy.deepcopy(j)  # positions are attached to a copy; the cached judgment stays as the judge gave it
    verify(j, text)

    def ok(e: dict) -> bool:
        return e.get("verdict") == "missing" or e.get("_at") is not None

    unverified = [e for _, e in _quoted_entries(j) if e.get("_at") is None]

    # meaning
    core = [c for c in j["claims"] if c.get("core") and c.get("verdict") in CLAIM_VERDICTS and ok(c)]
    a = sum(P["claim_points"][c["verdict"]] for c in core) / len(core) if core else 1.0
    stance_v = str(j["stance"].get("verdict", "same"))
    contradicted = sum(1 for c in j["claims"] if c.get("verdict") == "contradicted" and ok(c))
    major = sum(1 for x in j["additions"] if x.get("kind") == "major_claim" and ok(x))
    minor = sum(1 for x in j["additions"] if x.get("kind") == "minor_claim" and ok(x))
    fact_errors = sum(1 for f in j["facts"] if f.get("verdict") in ("altered", "missing") and ok(f))
    keep_missing = textsim.missing_items(text, inp.keep)
    m_meaning = (a ** P["meaning_power"] * P["stance"].get(stance_v, 1.0)
                 * P["major_factor"] ** (contradicted + major) * P["minor_factor"] ** minor
                 * P["fact_factor"] ** max(fact_errors, len(keep_missing)))

    # fluency
    n_words = max(len(textsim.words(text)), 1)
    faults = [f for f in j["faults"] if f.get("type") in P["fault_weights"] and ok(f)]
    at_joins = sum(1 for f in faults if any(f["_at"][0] - 1 <= hi and lo <= f["_at"][1] + 1 for lo, hi in inp.joins))
    weighted = sum(P["fault_weights"][f["type"]] for f in faults)
    per_100 = weighted / n_words * 100
    m_fluency = max(P["fluency_floor"], 1 - P["fluency_slope"] * per_100)
    by_type: dict[str, int] = {}
    for f in faults:
        by_type[f["type"]] = by_type.get(f["type"], 0) + 1

    mult = {"meaning": m_meaning, "fluency": m_fluency}
    opening = None
    if "opening" in P:
        op = j.get("opening") or {}
        opening = {"verdict": op.get("verdict") if op.get("_at") is not None else None, "note": op.get("note")}
        mult["opening"] = P["opening"].get(opening["verdict"], 1.0)

    score = 100.0
    for v in mult.values():
        score *= v
    return {
        "profile": inp.fmt, "score": round(score, 1),
        "band": next(name for floor, name in P["bands"] if round(score) >= floor),
        "multipliers": {k: round(v, 3) for k, v in mult.items()}, "opening": opening,
        "meaning": {"core_claims": len(core), "claim_average": round(a, 3),
                    "verdicts": {v: n for v in P["claim_points"] if (n := sum(c["verdict"] == v for c in core))},
                    "stance": stance_v, "contradicted": contradicted, "inventions": major, "minor_inventions": minor,
                    "facts": len(j["facts"]), "fact_errors": fact_errors, "must_keep_missing": keep_missing},
        "fluency": {"words": n_words, "faults": len(faults), "weighted": weighted,
                    "per_100_words": round(per_100, 2), "by_type": by_type, "at_joins": at_joins},
        "unverified": len(unverified),
    }


def summary_line(r: dict) -> str:
    return f"{r['score']:.0f} {r['band']} · " + " · ".join(f"{k} ×{v:.2f}" for k, v in r["multipliers"].items())


def regrade(run) -> tuple[dict, dict] | None:
    """Recompute the score from the cached judgment (no model call). Returns (record, result) or None."""
    from .report import DATA
    p = run.dir / DATA / GRADE_FILE
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["result"] = compute(rec["judgment"], inputs_from_run(run))
    p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec, rec["result"]


# ---------------------------------------------------------------- what report.py shows

def index_cell(run_dir: Path) -> str:
    """The run's entry in the grade column of runs/README.md."""
    from .report import DATA
    p = run_dir / DATA / GRADE_FILE
    res = json.loads(p.read_text(encoding="utf-8")).get("result") if p.exists() else None
    return f"{res['score']:.0f} {res['band']}" if res else "–"


def render_scores(run) -> list[str]:
    """Extra lines under the paraphrase checks. None here; report.py expects the function."""
    return []


def render_grade(run) -> list[str]:
    """The score card in the run's README, recomputed from the cached judgment."""
    from .report import cell, details, esc
    try:
        graded = regrade(run)
    except SystemExit:
        return []
    if graded is None:
        return []
    rec, r = graded
    j, m, mn, fl = rec["judgment"], r["multipliers"], r["meaning"], r["fluency"]

    def table(head: list[str], rows: list[list]) -> str:
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join(cell(str(c or ""), 160) for c in row) + " |" for row in rows])

    verdicts = ", ".join(f"{n} {v}" for v, n in mn["verdicts"].items()) or "none"
    faults = ", ".join(f"{t} {n}" for t, n in fl["by_type"].items()) or "none"
    L = ["", f"## Grade: {r['score']:.0f} / 100, {r['band']}", "", "| axis | multiplier | from |", "|---|---:|---|",
         f"| meaning | ×{m['meaning']:.2f} | {mn['core_claims']} core claims: {verdicts} · stance {mn['stance']} · "
         f"{mn['inventions']} major / {mn['minor_inventions']} minor invented claims · {mn['fact_errors']} of "
         f"{mn['facts']} facts wrong or missing"
         + (f" · must-keep missing: {esc(', '.join(mn['must_keep_missing']))}" if mn["must_keep_missing"] else "") + " |",
         f"| fluency | ×{m['fluency']:.2f} | {fl['per_100_words']} weighted faults per 100 words ({faults}); "
         f"{fl['at_joins']} of {fl['faults']} at a join between spans |"]
    if r["opening"]:
        L.append(f"| opening | ×{m['opening']:.2f} | {r['opening']['verdict'] or 'not judged'}: "
                 f"{cell(str(r['opening']['note'] or ''), 200)} |")
    L += ["", f"Judge: {rec.get('model')}, {rec.get('attempts')} call(s), {rec.get('graded_at', '')}"
          + (f" · {r['unverified']} label(s) left out: their quote is not in the text" if r["unverified"] else "") + ".", ""]
    L.append(details(f"Meaning: {len(j['claims'])} claims, {len(j['facts'])} facts", table(
        ["point", "kind", "verdict", "quote"],
        [[c.get("claim"), "core" if c.get("core") else "detail", c.get("verdict"), c.get("quote")] for c in j["claims"]]
        + [[f.get("fact"), "fact", f.get("verdict"), f.get("quote")] for f in j["facts"]])))
    for title, key, kind in (("Additions", "additions", "kind"), ("Fluency faults", "faults", "type")):
        if j[key]:
            L += ["", details(f"{title}: {len(j[key])}", table(
                [kind, "quote", "note"], [[e.get(kind), e.get("quote"), e.get("note")] for e in j[key]]))]
    return L


# ---------------------------------------------------------------- command

def _resolve(arg: str) -> Path:
    from .cli import RUNS
    p = Path(arg)
    for cand in (p, RUNS / arg, RUNS / p.name):
        if (cand / "data" / "meta.json").exists():
            return cand.resolve()
    raise SystemExit(f"grade: no run called {arg}")


async def grade_cmd(args: argparse.Namespace) -> None:
    from . import cli, report
    if args.all:
        dirs = [d for d in sorted(cli.RUNS.iterdir()) if d.is_dir() and is_paraphrase(d)]
    else:
        dirs = [_resolve(r) for r in args.run]
    if not dirs:
        raise SystemExit("grade: name a run, or use --all")
    model = cli.resolve_model(args.model, args.backend, DEFAULT_JUDGE)
    cli.subscription_login(model)
    for d in dirs:
        try:
            run, p = report.load_run(d), d / report.DATA / GRADE_FILE
            if args.redo or not p.exists():
                rec = await judge(inputs_from_run(run), model)
                p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            _, res = regrade(run)
            report.render_run(d)
            print(f"{d.name}: {summary_line(res)}")
        except SystemExit as e:
            cli.log(str(e))
    report.render_index(cli.RUNS)


def add_parser(sub) -> None:
    import asyncio
    p = sub.add_parser("grade", help="score a paraphrase run 0-100 on meaning and fluency (one model call, no GPU)")
    p.add_argument("run", nargs="*", help="run names or folders")
    p.add_argument("--all", action="store_true", help="every paraphrase run (graded ones are only rescored)")
    p.add_argument("--redo", action="store_true", help="ask the judge again instead of reusing data/grade.json")
    p.add_argument("--model", help=f"judge model (default {DEFAULT_JUDGE}, or the Codex default)")
    p.add_argument("--backend", choices=["claude", "codex"], help="your Claude or your ChatGPT login")
    p.set_defaults(fn=lambda a: asyncio.run(grade_cmd(a)))
