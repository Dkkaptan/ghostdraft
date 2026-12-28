"""Markdown reports for a run: what the orchestrator did, step by step, and where every word came from.

A run folder looks like this:

    README.md         overview: settings, result, attributed final text, where time and tokens went
    trajectory.md     every step: thinking, notes, tool calls and their results, draft-to-draft changes
    final.md          the submitted text, nothing else (safe to copy)
    task.md           the task as given
    system_prompt.md  the orchestrator's system prompt (runs from 12 Dec 2026 on)
    samples/          gen_NNNN.txt: the files the tools read; do not edit
    data/             meta.json, events.jsonl (the trajectory, one event per line), transcript.jsonl

This module writes the overview, final.md and the index, and is the door to the rest: runlog.py (what a run
saves), runview.py (a saved run, read back), trajectory.py, mdfmt.py (markdown) and legacy.py (old folders).

Everything in the .md files is rebuilt from samples/ and data/, so the renderer can change and
`ghostdraft report` regenerates all runs. events.jsonl is written live by `ghostdraft construction`; runs made before
it existed are converted from the Claude Code session transcript (see legacy.py).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .legacy import LEGACY_FILES, events_from_transcript, import_transcript, upgrade_legacy  # noqa: F401
from .mdfmt import LEGEND, cell, chip, details, dur, esc, fence, num, prose
from .runlog import DATA, EventLog, load_events, load_meta, patch_usage, save_transcript  # noqa: F401
from .runview import Run, _nav, _sample_link, _title, build_steps, load_run  # noqa: F401
from .splice import Spliced
from .trajectory import render_trajectory


def _when(run: Run) -> str:
    try:
        return datetime.strptime(run.name[:15], "%Y%m%d-%H%M%S").strftime("%-d %b %Y, %H:%M")
    except ValueError:
        return run.name


def _saved_rate(run: Run) -> str:
    """"81.2% copied", as the run recorded it, or nothing. It is never worked out again here: after a change of
    definition, an old run would get another number than the one it was run and judged on."""
    rate = run.meta.get("copy_rate")
    return "" if rate is None else f"**{rate:.1%} copied**"


def _penalties(m: dict) -> str:
    """The penalties of a run, for its settings. Runs from before them have none."""
    if "repetition_penalty" not in m:
        return ""
    return "".join(f", {name} penalty " + ("off unless the planner used it" if m[key] is None else f"{m[key]:g}")
                   for name, key in (("repetition", "repetition_penalty"), ("frequency", "frequency_penalty"))) \
        + (" (the server ignored them)" if m.get("penalties_ignored") else "")


def render_readme(run: Run) -> str:
    m, sp = run.meta, run.final
    L = [f"# {esc(_title(run))}", _nav("README.md", run), ""]
    status = "submitted" if sp else "**not submitted**"
    L.append(f"`{run.name}` · {_when(run)} · {m.get('model', '?')} ({m.get('effort', '?')}) steering "
             f"{m.get('base_model', 'base model').split('/')[-1]} · {status}")
    L.append("")
    steps = run.steps
    if sp:
        rate = _saved_rate(run)
        L.append((f"{rate} (target {m.get('copy_target', 0):.0%}) · " if rate else "")
                 + f"{m.get('tokens') or sp.tokens} tokens · "
                 f"{len(steps)} steps · {dur(m.get('seconds'))} · {m.get('sample_calls', len(run.sample_calls))} "
                 f"sample calls → {m.get('samples_drawn', '?')} samples"
                 + (f" · ${m['api_equivalent_cost_usd']:.2f} API-equivalent" if m.get("api_equivalent_cost_usd") else ""))
    elif m.get("stop"):
        L.append(f"Stopped: {esc(str(m['stop']))}")

    L += ["", "## Settings", "", "| | |", "|---|---|"]
    ctx = m.get("context_files")
    rows = [("orchestrator", f"{m.get('model', '?')} · effort {m.get('effort', '?')}"),
            ("base model", m.get("base_model", "?")),
            ("copy tags", m.get("tags", "offset") + (" (`<copy gen=N>text</copy>`)" if m.get("tags") == "quote"
                                                     else " (`<copy gen= c0= c1=/>` found with `locate`)")),
            ("copy target", f"{m['copy_target']:.0%}" if m.get("copy_target") is not None else "–"),
            *([("copy floor (hard)", f"{m['min_copy']:.0%}: " + ("met" if m.get("min_copy_met") else
                                                               "not met (nothing submitted)" if m.get("min_copy_met") is False
                                                               else "no submission")
                + (f" · submit refused {m['floor_refusals']}× below it" if m.get("floor_refusals") else "")
                + (f" · up to {m['extra_budget']} extra sample calls while unmet" if m.get("extra_budget") else ""))]
              if m.get("min_copy") is not None else []),
            *([("brief", "yes: copying from the task does not count" if m.get("brief") else "no")]
              if not run.current_rate else []),
            ("sample budget", str(m.get("budget", "–"))),
            *([("sampling", f"temperature {m.get('temperature') or 'chosen by the planner'}, "
                            f"top_p {m['top_p']}, min_p {m.get('min_p', 0)}" + _penalties(m))] if "top_p" in m else []),
            ("context documents", ", ".join(f"gen {c['gen']} = {c['name']}" for c in ctx) if ctx else
             ", ".join(f"gen {g}" for g in sorted(run.input_ids - {1})) or "none"),
            ("thinking text", m.get("thinking_display", "omitted (only token counts were kept)"))]
    if m.get("mode") == "paraphrase":
        if "request_words" in m:
            made = f"a request of {m['request_words']} words with {m['facts']} facts"
        else:  # up to V2 the source was taken apart into points
            made = (f"{m['core_points']} fixed points, {m.get('optional_points', 0)} optional, "
                    if "core_points" in m else f"{m.get('units', '?')} points, ") + f"{m.get('must_keep', '?')} must-keep items"
        rows = [("mode", "paraphrase: the orchestrator worked from a task made from the source ([task.md](task.md)) and "
                         "never saw the source ([data/source.md](data/source.md))"),
                ("paraphrase brief", f"{made}, made by "
                          f"{m.get('extract_model') or 'a saved brief'}, shuffled with seed {m.get('shuffle_seed')}"),
                *rows]
    L += [f"| {k} | {esc(str(v)) if '`' not in str(v) and '](' not in str(v) else v} |" for k, v in rows]

    if sp:
        own = sum(len(s.text) for s in sp.segments if s.source is None)
        inp = sum(len(s.text) for s in sp.segments if s.source in run.input_ids)
        base = len(sp.text) - own - inp
        shares = run.current_rate  # a share by source is the copy rate again, so only where measuring again is safe
        toks = run.token_sources(sp) if shares else {}
        n_tok = max(sum(toks.values()), 1)
        L += ["", "## Where the words came from", "",
              LEGEND + (" (the task's own wording never counts as copied)" if 1 in run.exclude else "")
              + " · hover any span to see its source", "",
              prose(run.pieces(sp)), "",
              "| source | spans | chars |" + " tokens | share of tokens |" * shares,
              "|---|---:|---:|" + "---:|---:|" * shares]
        agg: dict = {}
        for s in sp.segments:
            if s.text:
                a = agg.setdefault(s.source, [0, 0])
                a[0] += 1
                a[1] += len(s.text)
        total = max(len(sp.text), 1)
        for src, (k, ch) in sorted(agg.items(), key=lambda kv: -(toks.get(kv[0], 0) if shares else kv[1][1])):
            if src is None:
                label = chip("Claude (own words)", "claude")
            elif src in run.input_ids:
                label = chip(run.source_label(src), "input")
            else:
                label = f"{chip('base model', 'base')} [gen {src}]({_sample_link(src)})"
            t = toks.get(src, 0)
            L.append(f"| {label} | {k} | {ch:,} |" + (f" {t:,} | {t / n_tok:.0%} |" if shares else ""))
        L.append(f"| **total** | {len(sp.segments)} | {len(sp.text):,} |" + (f" {n_tok:,} | 100% |" if shares else ""))
        if shares:
            own_t = toks.get(None, 0)
            inp_t = sum(v for k, v in toks.items() if k in run.input_ids)
            L += ["", f"By token: {chip('base model', 'base')} **{(n_tok - own_t - inp_t) / n_tok:.0%}** · "
                      f"{chip('Claude', 'claude')} **{own_t / n_tok:.0%}** · {chip('task and documents', 'input')} "
                      f"**{inp_t / n_tok:.0%}** of {n_tok:,} o200k tokens. By character: base model {base / total:.0%} · "
                      f"Claude {own / total:.0%} · inputs {inp / total:.0%}."]
        else:
            L += ["", "This run's copy rate was saved under an earlier definition, so it is not broken down by source."]
        if o := m.get("own_words"):
            L += ["", f"The planner's longest unbroken stretch: {o['longest_run']} words"
                  + (f" («{esc(o['longest_run_text'])}»)" if o["longest_run"] else "")
                  + f". Its largest share of one paragraph: {o['worst_paragraph']:.0%}"
                  + (f" («{esc(o['worst_paragraph_text'])}…»)" if o["worst_paragraph"] else "") + "."]

    if sp and m.get("mode") == "paraphrase":
        L += ["", *render_paraphrase_checks(run, sp)]

    if steps:
        calls = [c for st in steps for c in st.calls]
        by = {}
        for c in calls:
            by.setdefault(c.name, []).append(c)
        model_t = sum(st.model_time or 0 for st in steps)
        L += ["", "## Where the time and tokens went", "",
              "| | calls | time | |", "|---|---:|---:|---|",
              f"| Claude thinking and writing | {len(steps)} steps | {dur(model_t)} | "
              f"{num(sum(st.usage.get('output', 0) for st in steps))} output tokens, "
              f"{num(sum(st.usage.get('thinking', 0) or 0 for st in steps))} of them thinking |"]
        for name, cs in sorted(by.items(), key=lambda kv: -sum(c.wait or 0 for c in kv[1])):
            extra = ""
            if name == "sample":
                extra = f"{sum(len(s.gens) for s in run.sample_calls)} samples"
            elif name == "locate":
                extra = f"{sum(len(c.input.get('spans') or [1]) for c in cs)} spans"
            L.append(f"| {name} | {len(cs)} | {dur(sum(c.wait or 0 for c in cs))} | {extra} |")
        L += ["", "Step by step: [trajectory.md](trajectory.md)."]
    return "\n".join(L) + "\n"


def paraphrase_checks(run: Run, sp: Spliced) -> dict | None:
    """Recomputed from data/source.md and data/brief.json, so `ghostdraft report` picks up metric changes."""
    src_p, brief_p = run.dir / DATA / "source.md", run.dir / DATA / "brief.json"
    if not src_p.exists():
        return run.meta.get("paraphrase")
    from .paraphrase import paraphrase_checks as compute
    keep = json.loads(brief_p.read_text(encoding="utf-8"))["brief"]["must_keep"] if brief_p.exists() else []
    return compute(sp.text, src_p.read_text(encoding="utf-8"), [str(k) for k in keep])


def render_paraphrase_checks(run: Run, sp: Spliced) -> list[str]:
    c = paraphrase_checks(run, sp)
    if not c:
        return []
    p = c["plan"]
    miss = c["must_keep_missing"]
    L = ["## Paraphrase checks", "",
         "How far the text kept the source's content and left its form. For reference, two early runs that "
         "followed their source sentence by sentence scored one-to-one 0.92 and 0.79, order 1.0, "
         "longest shared run 7 words.", "",
         "| check | value | |", "|---|---:|---|",
         f"| must-keep items missing | {len(miss)} | {esc(', '.join(miss)) if miss else 'all present'} |",
         f"| longest word run shared with the source | {c['longest_shared_run']} | "
         f"{esc(c['longest_shared_run_text']) if c['longest_shared_run'] >= 4 else ''} |",
         f"| source sentences rewritten one-to-one | {'–' if p['one_to_one'] is None else p['one_to_one']} | "
         f"{p['pairs']} of {p['source_sentences']} source sentences have a mutual best match (near 1 = sentence-by-sentence rewrite) |",
         f"| order kept (Kendall's tau of matched pairs) | {'–' if p['order'] is None else p['order']} | "
         "1 = source order, 0 = rebuilt |"]
    for k, r in enumerate(run.meta.get("reviews") or [], 1):
        found = "; ".join(f"{x['type']}: {x['note']}" for x in r["problems"]) or r.get("error") or "nothing wrong"
        L += [*(["", "Content checks at submit, against the source:", ""] if k == 1 else []), f"{k}. {esc(found)}"]
    if check := run.meta.get("check"):
        L += ["", "Compared with the source after the text was final:", "", prose([(str(check), None)])]
    return L


def add_check(run_dir: Path, found: str, cost: float) -> None:
    """Add a paraphrase's comparison with its source, made after the run, to its meta and README."""
    m = load_meta(run_dir)
    m["check"], m["review_cost_usd"] = found, round(cost, 4)
    if m.get("total_cost_usd") is not None:
        m["total_cost_usd"] = round(m["total_cost_usd"] + cost, 4)
    (run_dir / DATA / "meta.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    render_run(run_dir)
    render_index(run_dir.parent)


def render_final(run: Run) -> str:
    """The final text coloured by source, then the same text plain, for copying."""
    sp = run.final
    L = [f"# Final text · {esc(_title(run))}", _nav("final.md", run), ""]
    if sp is None:  # written all the same: every page links here
        return "\n".join(L + ["*No submitted text is recorded for this run.*"]) + "\n"
    if run.current_rate:
        toks = run.token_sources(sp)
        n = max(sum(toks.values()), 1)
        own, inp = toks.get(None, 0), sum(v for k, v in toks.items() if k in run.input_ids)
        split = (f"{n:,} tokens: {chip('base model', 'base')} {(n - own - inp) / n:.0%} · "
                 f"{chip('Claude', 'claude')} {own / n:.0%} · {chip('task or documents', 'input')} {inp / n:.0%}")
    else:
        split = f"{run.meta.get('tokens') or sp.tokens:,} tokens"
    L += [" · ".join(filter(None, [_saved_rate(run), split])), "",
          LEGEND + " · hover a span to see its source", "",
          prose(run.pieces(sp), quote=False), "", "---", "",
          details("Plain text, for copying", fence(sp.text))]
    return "\n".join(L) + "\n"


def render_run(run_dir: Path) -> Run:
    run = load_run(run_dir)
    (run_dir / "README.md").write_text(render_readme(run), encoding="utf-8")
    (run_dir / "trajectory.md").write_text(render_trajectory(run), encoding="utf-8")
    (run_dir / "final.md").write_text(render_final(run), encoding="utf-8")
    if not (run_dir / "task.md").exists():
        (run_dir / "task.md").write_text(run.task, encoding="utf-8")
    return run


def render_index(runs_dir: Path) -> None:
    rows = []
    for d in sorted((p for p in runs_dir.iterdir() if p.is_dir() and load_meta(p)), reverse=True):
        m = load_meta(d)
        task_p = next((p for p in (d / "task.md", d / "task.txt") if p.exists()), None)
        first = next((ln.strip() for ln in (task_p.read_text(encoding="utf-8") if task_p else "").splitlines()
                      if ln.strip()), "")
        cost = m.get("total_cost_usd") or m.get("api_equivalent_cost_usd")
        copy = f"{m['copy_rate']:.0%}" if m.get("copy_rate") is not None else "—"
        rows.append(f"| [{d.name}]({d.name}/README.md) | {cell(first, 60)} | "
                    f"{copy if m.get('submitted', True) else 'not submitted'} | {num(m.get('tokens'))} | "
                    f"{m.get('steps', m.get('turns', '–'))} | {dur(m.get('seconds'))} | "
                    f"{m.get('sample_calls', '–')} → {m.get('samples_drawn', '–')} | "
                    f"{m.get('locate_calls', '–')} | {m.get('check_calls', '–')} | {m.get('tags', 'offset')}"
                    f"{' · paraphrase' if m.get('mode') == 'paraphrase' else ''}"
                    " | "
                    f"{f'${cost:.2f}' if cost else '–'} |")
    L = ["# GHOSTDRAFT runs", "",
         f"{len(rows)} runs, newest first. Each run's overview links to its trajectory and final text. "
         "Rebuilt after every `ghostdraft construction` or `ghostdraft paraphrase`; `ghostdraft report` rebuilds everything.", "",
         f"| run | task | copied | tokens | steps | time | sample calls → samples | locate | check | tags | cost |",
         f"|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|", *rows, "",
         "*cost* is the API-equivalent price the SDK reports (for paraphrase runs, brief extraction included); "
         "runs use the subscription login. "
         "*steps* are the orchestrator's model responses."]
    (runs_dir / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
