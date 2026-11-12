"""What each agent did in a run, read from the work folder: where the planner, coder and eyes go wrong.

    python tools/agent_report.py                      # default work folder (config.WORK_DIR, e.g. /tmp/sphere)
    python tools/agent_report.py --work_dir /tmp/grid_cmp/sphere --out report.md

Reads <work_dir>/<part>/log.jsonl (pipeline events) and <work_dir>/<part>/agents.jsonl (every model call: prompt,
reply, seconds, tokens, finish reason). Writes a markdown report and prints the overview.
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_cad import config  # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def error_kind(text: str) -> str:
    """One line that names a failure: the last exception line of a traceback, or the first line."""
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    if not lines:
        return "(empty)"
    exc = [ln for ln in lines if re.match(r"^[\w.]+(Error|Exception|Fail\w*|NotDone|Interrupt)\b", ln)]
    line = exc[-1] if exc else lines[-1]
    line = re.sub(r"\d+(\.\d+)?", "N", line)  # numbers vary between parts; group by the message
    return line[:140]


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.mean(xs), 1) if xs else None


def agent_table(calls: list[dict]) -> list[str]:
    by = defaultdict(list)
    for c in calls:
        if c.get("event") != "json_parse_failed":
            by[c.get("agent", "?")].append(c)
    parse_fail = Counter(c.get("agent", "?") for c in calls if c.get("event") == "json_parse_failed")
    rows = ["| agent | calls | failed | empty | cut off (max tokens) | JSON broken | mean s | max s | tokens in | tokens out |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for agent, cs in sorted(by.items()):
        rows.append(
            f"| {agent} | {len(cs)} | {sum('error' in c for c in cs)} | {sum(c.get('ok') is False and 'error' not in c for c in cs)}"
            f" | {sum(c.get('finish_reason') == 'length' for c in cs)} | {parse_fail.get(agent, 0)}"
            f" | {mean([c.get('seconds') for c in cs])} | {max((c.get('seconds') or 0) for c in cs)}"
            f" | {mean([c.get('prompt_tokens') for c in cs])} | {mean([c.get('completion_tokens') for c in cs])} |")
    return rows


def part_section(name: str, events: list[dict], calls: list[dict]) -> tuple[list[str], dict]:
    coder = [e for e in events if e.get("stage") == "coder"]
    cands = [e for e in events if e.get("stage") == "candidate" and not str(e.get("tag", "")).startswith("lazy")]
    lazy = [e for e in events if e.get("stage") == "candidate" and str(e.get("tag", "")).startswith("lazy")]
    planner = [e for e in events if e.get("stage") == "planner"]
    eyes = [e for e in events if e.get("stage") == "eyes"]
    errors = [e for e in events if e.get("stage") == "error"]

    script_fail = [e for e in coder if str(e.get("feedback", "")).startswith("The script failed")]
    stuck_script = sum("same script" in str(e.get("note", "")) for e in coder)
    stuck_score = sum("same score" in str(e.get("note", "")) for e in coder)
    call_fail = [e for e in coder if e.get("note") and "stuck" not in str(e.get("note"))]
    invalid = [c for c in cands if c.get("total") is None]
    valid = [c for c in cands if c.get("total") is not None]
    totals = [c["total"] for c in valid]
    validator = Counter()
    for c in valid:
        for p in str(c.get("feedback", "")).split("; "):
            if p:
                validator[re.sub(r"-?\d+(\.\d+)?%?", "N", p.split(",")[0])[:90]] += 1

    stats = {"attempts": len(coder) + len(cands), "script_fail": len(script_fail), "invalid": len(invalid),
             "valid": len(valid), "stuck": stuck_script + stuck_score, "call_fail": len(call_fail),
             "best_model": max(totals) if totals else None, "best_lazy": max((c["total"] or 0) for c in lazy) if lazy else None,
             "planner_ok": bool(planner), "fail_kinds": Counter(error_kind(e["feedback"].split("\n", 1)[-1]) for e in script_fail)}

    out = [f"### {name}", ""]
    out.append(f"- **planner**: {'ok' if planner else 'FAILED'}"
               + (f" - {errors[0]['note']}" if not planner and errors else ""))
    out.append(f"- **coder**: {len(cands)} scripts ran, {len(valid)} gave one valid solid, {len(invalid)} ran but no valid solid, "
               f"{len(script_fail)} crashed, {len(call_fail)} model-call failures, {stuck_script} repeated script, "
               f"{stuck_score} repeated score")
    if totals:
        out.append(f"- **model scores in order**: {' -> '.join(f'{t:.2f}' for t in totals)}  (best lazy: {stats['best_lazy']})")
    if stats["fail_kinds"]:
        out.append("- **why scripts crashed**: " + "; ".join(f"{k} (x{n})" for k, n in stats["fail_kinds"].most_common(4)))
    if validator:
        out.append("- **validator complaints on valid solids**: " + "; ".join(f"{k} (x{n})" for k, n in validator.most_common(4)))
    if eyes:
        out.append(f"- **eyes**: {len(eyes)} checks, {sum(bool(e.get('ok')) for e in eyes)} said ok")
    cut = [c for c in calls if c.get("finish_reason") == "length"]
    if cut:
        out.append(f"- **cut off at max tokens**: {Counter(c.get('agent') for c in cut)}")
    out.append("")
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=config.WORK_DIR)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    parts = sorted((d for d in a.work_dir.glob("test_case_*") if d.is_dir()), key=lambda p: (len(p.name), p.name))
    if not parts:
        sys.exit(f"no test_case_* folders in {a.work_dir}")

    all_calls, sections, stats = [], [], {}
    for d in parts:
        calls = read_jsonl(d / "agents.jsonl")
        all_calls += calls
        sec, st = part_section(d.name, read_jsonl(d / "log.jsonl"), calls)
        sections += sec
        stats[d.name] = st

    fails = Counter()
    for st in stats.values():
        fails.update(st["fail_kinds"])
    lines = ["# Agent report", "", f"Work folder: `{a.work_dir}`", "", "## Model calls per agent", ""]
    lines += agent_table(all_calls) if all_calls else ["(no agents.jsonl: run with AGENT_LOG=1, the default)"]
    lines += ["", "## Coder per part", "",
              "| part | scripts | valid solid | no valid solid | crashed | stuck | best model | best lazy |",
              "|---|---|---|---|---|---|---|---|"]
    for name, st in stats.items():
        bm = f"{st['best_model']:.3f}" if st["best_model"] is not None else "-"
        bl = f"{st['best_lazy']:.3f}" if st["best_lazy"] is not None else "-"
        lines.append(f"| {name} | {st['valid'] + st['invalid']} | {st['valid']} | {st['invalid']} | {st['script_fail']} "
                     f"| {st['stuck']} | {bm} | {bl} |")
    lines += ["", "## Most common reasons a script crashed (all parts)", ""]
    lines += [f"- {k} (x{n})" for k, n in fails.most_common(10)] or ["- none"]
    lines += ["", "## Per part", ""] + sections
    lines += ["", "Raw material: `<work_dir>/<part>/agents.jsonl` (every prompt and reply), `<part>/log.jsonl`, "
              "`<part>/<tag>.py` (each script), `<work_dir>/prompts/<key>.md` (system prompts)."]
    text = "\n".join(lines)
    out = a.out or a.work_dir / "agent_report.md"
    out.write_text(text, encoding="utf-8")
    print(text.split("## Per part")[0])
    print(f"Full report: {out}")


if __name__ == "__main__":
    main()
