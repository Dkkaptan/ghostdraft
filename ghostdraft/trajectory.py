"""trajectory.md: every step of a run, with its thinking, tool calls, results and the changes between drafts."""

from __future__ import annotations

import re
from pathlib import Path

from .mdfmt import LEGEND, cell, chip, clock, details, dur, esc, fence, gen_list, num, prose, redline, slug
from .runview import Call, Run, Step, _nav, _prompt_list, _sample_link, _title, _used_chars


def step_label(st: Step) -> str:
    """'Step 10 · locate ×8': the heading of a step (also its anchor in trajectory.md)."""
    groups: list[list] = []
    for c in st.calls:
        if groups and groups[-1][0] == c.name:
            groups[-1][1] += 1
        else:
            groups.append([c.name, 1])
    names = " + ".join(f"{n} ×{k}" if k > 1 else n for n, k in groups)
    return f"Step {st.n} · {names or ('ghostdraft message' if st.notes else 'message')}"


def _merge_locates(calls: list[Call]) -> list:
    """Consecutive locate calls in one step become one item (older runs sent one span per call)."""
    out: list = []
    for c in calls:
        if c.name == "locate" and out and isinstance(out[-1], list):
            out[-1].append(c)
        else:
            out.append([c] if c.name == "locate" else c)
    return out


def _locate_rows(c: Call) -> list[tuple[dict, str]]:
    i = c.input
    spans = i.get("spans") or ([{"gen": i.get("gen"), "text": i.get("text", "")}] if "gen" in i else [])
    res = {int(m.group(1)): m.group(2) for m in re.finditer(r"^(\d+)\. (.*)$", c.result or "", re.M)}
    rows = []
    for k, sp in enumerate(spans, 1):
        r = res.get(k) or ((c.result or "no result").strip() if len(spans) == 1 else "")
        rows.append((sp, "found" if r.startswith("<copy") else r))
    return rows


def _temperature(run: Run, i: dict) -> float:
    """What a sample call was drawn at: the user's fixed value, else what the planner asked for."""
    fixed = run.meta.get("temperature")
    return fixed if fixed is not None else i.get("temperature", 1.05)


def _penalties(run: Run, i: dict) -> str:
    """The penalties of a sample call that were on: the user's fixed value, else what the planner asked for."""
    out = ""
    for name, off in (("repetition", 1), ("frequency", 0)):
        fixed = run.meta.get(f"{name}_penalty")
        v = fixed if fixed is not None else i.get(f"{name}_penalty", off)
        out += f" · {name} penalty {v}" if v != off else ""
    return out


def _draw_size(run: Run, i: dict) -> tuple[int, int]:
    """The samples and tokens of a draw: what the planner asked for, else the default the run had."""
    n, length = (3, 200) if "prompts" in i else (8, 200) if run.current_rate else (4, 300)
    return i.get("n", n), i.get("max_tokens", length)


def _prompt_details(i: dict) -> str:
    ps = _prompt_list(i)
    if len(ps) == 1:
        tail = ps[0].rstrip()[-60:].replace("\n", " ")
        return details(f"Prompt · {len(ps[0]):,} chars · ends “…{tail}”", fence(ps[0]))
    return "\n\n".join(details(f"Prompt {k} of {len(ps)} · {len(p):,} chars · ends “…{p.rstrip()[-60:].replace(chr(10), ' ')}”",
                                 fence(p)) for k, p in enumerate(ps, 1))


def _tag_errors(result: str) -> list[str]:
    """The tags a check or a submit could not resolve. Check results list them as "ERROR: " lines, and in older runs
    after "ERRORS:"."""
    head = result.split("--- assembled text ---")[0]
    if "ERRORS:" in head:
        lines = head.split("ERRORS:", 1)[1].splitlines()
    elif result.startswith(("Not submitted;", "Not submitted:\n")):
        lines = result.split("\n")[1:]
    else:
        lines = [ln.removeprefix("ERROR: ") for ln in head.split("\n") if ln.startswith("ERROR: ")]
    return [ln for ln in lines if ln.strip()]


def _call_summary(run: Run, c) -> tuple[str, str]:
    """(action, outcome) for the timeline table."""
    if isinstance(c, list):  # merged locate calls
        rows = [r for x in c for r in _locate_rows(x)]
        found = sum(1 for _, r in rows if r == "found")
        return f"locate{f' ×{len(c)}' if len(c) > 1 else ''} · {len(rows)} span{'s' * (len(rows) != 1)}", \
            f"{found}/{len(rows)} found"
    i = c.input
    if c.result is None:
        out = "no result (run ended)"
    elif c.is_error:
        out = "error: " + cell(c.result.splitlines()[0] if c.result else "", 60)
    else:
        out = ""
    if c.name == "sample":
        n, length = _draw_size(run, i)
        act = (f"sample · {len(_prompt_list(i))} prompts × " if "prompts" in i else "sample · ") \
            + f"n={n} · T={_temperature(run, i)} · max {length}{_penalties(run, i)}"
        sc = next((s for s in run.sample_calls if s.call is c), None)
        if sc and not out:
            used = sum(1 for g in sc.gens if g in run.used)
            out = f"gen {gen_list(sc.gens)} · {used} used · waited {dur(c.wait)}"
    elif c.name == "check_copy_rate":
        act = "check_copy_rate"
        if not out:
            m = re.search(r"copy rate: ([\d.]+%) of (\d+) tokens", c.result)
            errs = len(_tag_errors(c.result))
            out = (f"**{m.group(1)}** of {m.group(2)} tok" if m else cell(c.result, 50)) + \
                  (f" · {errs} bad tag{'s' * (errs != 1)}" if errs > 0 else "")
    elif c.name == "submit":
        act = "submit"
        if not out:
            if c.result.startswith("Submitted"):
                out = "**accepted** · " + c.result.split("(")[1].split(")")[0]
            else:
                errs = len(_tag_errors(c.result))
                out = "rejected · " + (f"{errs} bad tag{'s' * (errs != 1)}" if errs else cell(c.result, 50))
    elif c.name in ("Read", "Grep", "Glob"):
        target = i.get("file_path") or i.get("pattern") or i.get("path") or ""
        act = f"{c.name} `{Path(target).name if c.name == 'Read' else cell(target, 40)}`"
        out = out or f"{num(len(c.result))} chars"
    else:
        act, out = c.name, out or cell(c.result or "", 50)
    return act, out


def _thinking_block(st: Step) -> str:
    tok = st.usage.get("thinking")
    head = "**Thinking**" + (f" · {num(tok)} tokens" if tok else "") + \
           (f" · {dur(st.think_ms / 1000)}" if st.think_ms else "")
    if st.thinking:
        body = "\n\n".join(st.thinking)
        return f"> {head}\n>\n" + "\n".join(f"> {ln}" if ln.strip() else ">" for ln in body.splitlines())
    if tok:
        return f"> {head} · *text not recorded*"
    return ""


def _render_locates(calls: list[Call]) -> str:
    rows = [r for c in calls for r in _locate_rows(c)]
    took = sum(c.wait or 0 for c in calls[-1:])
    head = f"**locate**{f' ×{len(calls)} (parallel calls)' if len(calls) > 1 else ''} · {len(rows)} " \
           f"span{'s' * (len(rows) != 1)}" + (f" · took {dur(took)}" if took >= 0.5 else "")
    table = ["| # | gen | passage | result |", "|---:|---:|---|---|"]
    table += [f"| {k} | {sp.get('gen')} | {cell(sp.get('text', ''), 70)} | {cell(r, 90)} |"
              for k, (sp, r) in enumerate(rows, 1)]
    return head + "\n\n" + "\n".join(table)


def _render_call(run: Run, c, prev_assembled: list) -> str:
    if isinstance(c, list):
        return _render_locates(c)
    out = []
    i = c.input
    wait = f" · took {dur(c.wait)}" if c.wait is not None and c.wait >= 0.5 else ""
    if c.name == "sample":
        sc = next((s for s in run.sample_calls if s.call is c), None)
        n, length = _draw_size(run, i)
        out.append(f"**sample** · " + (f"{len(_prompt_list(i))} prompts × " if "prompts" in i else "")
                   + f"n={n} · temperature {_temperature(run, i)} · max {length} tokens{_penalties(run, i)}{wait}")
        out.append(_prompt_details(i))
        if c.is_error or c.result is None:
            out.append(f"**Error:** {esc(c.result or 'no result')}")
        elif sc:
            rows = ["| gen | chars | used in final | opening |", "|---:|---:|---:|---|"]
            for g in sc.gens:
                txt = run.sample_text(g) or ""
                u = _used_chars(run.used.get(g, []))
                rows.append(f"| [{g}]({_sample_link(g)}) | {len(txt):,} | {f'**{u:,}**' if u else '–'} | "
                            f"{cell(txt.strip(), 90)} |")
            out.append("\n".join(rows))
            if sc.left is not None:
                out.append(f"*{sc.left} sample calls left*")
    elif c.name in ("check_copy_rate", "submit"):
        draft = i.get("draft", "")
        if c.name == "submit":
            verdict = "accepted" if (c.result or "").startswith("Submitted") else "rejected"
            out.append(f"**submit** → **{verdict}**{wait}" +
                       (" · final text in [final.md](final.md)" if verdict == "accepted" else ""))
        else:
            m = re.search(r"copy rate: ([\d.]+%) of (\d+) tokens(?: \(target ([\d.]+%)\))?", c.result or "")
            out.append("**check_copy_rate** → " + (f"**{m.group(1)}** of {m.group(2)} tokens"
                                                    + (f" (target {m.group(3)})" if m.group(3) else "")
                                                    if m else esc(c.result or "no result")))
        if errs := _tag_errors(c.result or ""):
            out.append("Tags that did not resolve:\n\n" + "\n".join(f"- {esc(e)}" for e in errs))
        elif c.name == "submit" and not (c.result or "").startswith("Submitted"):
            out.append(prose([(c.result or "no result", None)]))
        sp = run.splice(draft)
        # the rate the run itself reported; measuring again is only safe under the definition it ran with
        m = re.search(r"copy rate: ([\d.]+%)|^Submitted \(([\d.]+%) copied", c.result or "")
        rate = (m.group(1) or m.group(2)) if m else f"{sp.copy_rate:.1%}" if run.current_rate else None
        out.append(details(f"Draft with tags · {len(draft):,} chars", fence(draft)))
        out.append(details(f"Assembled text · {sp.tokens} tokens" + (f" · {rate} copied" if rate else ""),
                           LEGEND + "\n\n" + prose(run.pieces(sp)),
                           open_=c.name == "check_copy_rate" and not prev_assembled))
        if prev_assembled:
            step_n, before = prev_assembled[-1]
            if before == sp.text:
                out.append(f"*Assembled text unchanged since step {step_n}.*")
            else:
                pieces, rm, add = redline(before, sp.text)
                out.append(details(f"Changes since step {step_n} · −{rm} / +{add} words",
                                   chip("removed", "del") + " · " + chip("added", "ins") + "\n\n" + prose(pieces),
                                   open_=True))
        prev_assembled.append((None, sp.text))  # step number filled in by the caller
    else:
        def rel(v):  # paths inside the run folder, shown relative to it (even if the folder has moved)
            if isinstance(v, str):
                m = re.search(rf"/{re.escape(run.name)}(?:/(.*))?$", v)
                if m:
                    return m.group(1) or "."
            return v
        args = ", ".join(f"{k}: `{rel(v)}`" for k, v in i.items() if isinstance(v, (str, int, float)))
        out.append(f"**{c.name}** {args}{wait}")
        if c.result is not None:
            out.append(details(f"Result · {len(c.result):,} chars", fence(c.result)))
    return "\n\n".join(out)


def render_trajectory(run: Run) -> str:
    L = [f"# Trajectory · {esc(_title(run))}", _nav("trajectory.md", run), ""]
    if not run.steps:
        L.append("*No trajectory was recorded for this run.*")
        return "\n".join(L) + "\n"
    calls = [c for st in run.steps for c in st.calls]
    total_out = sum(st.usage.get("output", 0) for st in run.steps)
    total_think = sum(st.usage.get("thinking", 0) or 0 for st in run.steps)
    L.append(f"{len(run.steps)} steps · {len(calls)} tool calls · {num(total_out)} output tokens "
             f"({num(total_think)} thinking) · ends at {clock(run.steps[-1].end)}")
    L.append("")
    L.append("Times are minutes:seconds from the moment the task was sent. *Model* is how long Claude worked "
             "before the step's last block (thinking + writing the call); *took* is how long the tool ran.")
    L += ["", "## Timeline", "", "| step | at | model | out tok (thinking) | action | outcome |",
          "|---:|---:|---:|---:|---|---|"]
    for st in run.steps:
        acts = [_call_summary(run, c) for c in _merge_locates(st.calls)] or \
            ([("ghostdraft → Claude", cell(" ".join(st.notes), 60))] if st.notes else
             [("message", cell(" ".join(st.texts), 60))])
        tok = f"{num(st.usage.get('output'))} ({num(st.usage.get('thinking'))})" if st.usage else "–"
        heading = step_label(st)
        L.append(f"| [{st.n}](#{slug(heading)}) | {clock(st.end)} | {dur(st.model_time)} | {tok} | "
                 + "<br>".join(a for a, _ in acts) + " | " + "<br>".join(o for _, o in acts) + " |")
    prev_assembled: list = []
    for st in run.steps:
        heading = step_label(st)
        L += ["", "---", "", f"## {heading}", "",
              f"at **{clock(st.end)}** · model {dur(st.model_time)}" +
              (f" · {num(st.usage.get('output'))} output tokens" if st.usage.get("output") else "") +
              (f" · cache read {num(st.usage.get('cache_read'))}" if st.usage.get("cache_read") else ""), ""]
        tb = _thinking_block(st)
        if tb:
            L += [tb, ""]
        for t in st.notes:
            L += ["**ghostdraft → Claude** (the run had no accepted submission): " + t.strip(), ""]
        for t in st.texts:
            L += ["**Claude:** " + t.strip(), ""]
        for c in _merge_locates(st.calls):
            L += [_render_call(run, c, prev_assembled), ""]
            if prev_assembled and prev_assembled[-1][0] is None:
                prev_assembled[-1] = (st.n, prev_assembled[-1][1])
    if run.result:
        r = run.result
        L += ["", "---", "", "## End of run", "",
              f"{r.get('subtype', '?')}" + (f" · {r['terminal_reason']}" if r.get("terminal_reason") else "")
              + (f" · {r['turns']} turns" if r.get("turns") else "")
              + (f" · ${r['cost_usd']:.2f} API-equivalent" if r.get("cost_usd") else "")]
        if r.get("errors"):
            L.append("\n".join(f"- {esc(str(e))}" for e in r["errors"]))
    return "\n".join(L) + "\n"
