"""Old eyes (eyes.py) vs grid eyes (eyes_grid.py) on the same broken parts, same model, same renderer.

Each case is a reference part (rendered with render.py as the 8 "input" views, like the organisers' images) and a
candidate with one known defect (or none). Both checkers see exactly what they would see in the pipeline.
Ground truth per case: which axis views really differ (pixel diff of the two renders, same renderer = exact).

    $env:PYTHONPATH="src"                         # PowerShell; bash: export PYTHONPATH=src
    $env:OPENAI_BASE_URL="http://localhost:8000/v1"; $env:OPENAI_API_KEY="..."; $env:OPENAI_MODEL="Qwen/Qwen3.8-27B"
    python tools/compare_eyes.py [--out compare_out] [--only plate_missing_hole,housing_ok] [--workers 6]

Writes compare_out/<case>/{old.json,new.json,*.png} and compare_out/report.md. Finished cases are skipped on a
re-run (delete the folder or pass --rerun).
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cadquery as cq
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agentic_cad import config, eyes, eyes_grid, features, llm, render  # noqa: E402
from agentic_cad.io import Case  # noqa: E402
from agentic_cad.pipeline import evaluate, input_masks  # noqa: E402
from agentic_cad.validator import genus  # noqa: E402


# ---------------------------------------------------------------- test parts (one known change each)
def plate(holes=((-25, -10), (25, -10), (0, 15)), hole_d=8, boss=False):
    p = cq.Workplane("XY").box(80, 50, 10).edges("|Z").fillet(4)
    p = p.faces(">Z").workplane().pushPoints(list(holes)).hole(hole_d)
    if boss:
        p = p.faces(">Z").workplane().center(25, 15).circle(6).extrude(8)
    return p


def bracket(slot=True, rib=True, step_h=30):
    b = (cq.Workplane("XY").box(60, 40, 8)
         .faces(">Z").workplane().center(0, -16).rect(60, 8).extrude(step_h))
    if slot:
        b = b.faces(">Z").workplane().center(0, 0).slot2D(30, 8).cutThruAll()
    if rib:
        b = b.union(cq.Workplane("YZ").polyline([(-12, 4), (-12, 24), (8, 4)]).close().extrude(3, both=True))
    return b


def housing(bores=(-36, 0, 36), bore_d=30, screws=True, notch=True, flange=True, block_h=40):
    body = cq.Workplane("XY").box(120, 60, block_h).edges("|Z").fillet(3)
    if flange:
        body = body.union(cq.Workplane("XY").workplane(offset=block_h / 2)
                          .box(116, 44, 4, centered=(True, True, False)).edges("|Z").fillet(6))
    body = body.cut(cq.Workplane("XY").workplane(offset=-block_h)
                    .pushPoints([(x, 0) for x in bores]).circle(bore_d / 2).extrude(block_h * 3))
    if screws:
        pts = [(x + dx, dy) for x in bores for dx, dy in ((-17, -17), (17, 17))]
        body = body.cut(cq.Workplane("XY").workplane(offset=-block_h).pushPoints(pts).circle(1.8).extrude(block_h * 3))
    if notch:
        body = body.cut(cq.Workplane("YZ").workplane(offset=55).circle(10).extrude(10))
    return body


CASES = {
    "plate_ok": (plate, {}, "identical (should pass)"),
    "plate_missing_hole": (plate, {"holes": ((-25, -10), (25, -10))}, "top hole removed"),
    "plate_moved_hole": (plate, {"holes": ((-25, -10), (25, -10), (15, 15))}, "top hole moved 15 mm"),
    "plate_small_holes": (plate, {"hole_d": 4}, "holes 8 -> 4 mm"),
    "plate_extra_boss": (plate, {"boss": True}, "extra boss on top"),
    "bracket_ok": (bracket, {}, "identical (should pass)"),
    "bracket_no_slot": (bracket, {"slot": False}, "slot through the wall removed"),
    "bracket_no_rib": (bracket, {"rib": False}, "support rib removed"),
    "bracket_short_wall": (bracket, {"step_h": 20}, "wall 30 -> 20 mm"),
    "housing_ok": (housing, {}, "identical (should pass)"),
    "housing_missing_bore": (housing, {"bores": (-36, 0)}, "one fan bore removed"),
    "housing_small_bores": (housing, {"bore_d": 18}, "bores 30 -> 18 mm"),
    "housing_no_screws": (housing, {"screws": False}, "6 screw holes removed"),
    "housing_no_notch": (housing, {"notch": False}, "side notch removed"),
    "housing_no_flange": (housing, {"flange": False}, "flange plate removed"),
}


# ---------------------------------------------------------------- facts.json for a reference part
def facts_of(shape: cq.Shape) -> dict:
    """The organisers' facts.json fields the pipeline uses, measured on the reference (bbox-min frame)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.TopAbs import TopAbs_REVERSED
    box = shape.BoundingBox()
    lo = np.array([box.xmin, box.ymin, box.zmin])
    size = np.array([box.xlen, box.ylen, box.zlen])
    groups = {}
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cyl = BRepAdaptor_Surface(face.wrapped).Cylinder()
        if cyl.Direct() != (face.wrapped.Orientation() == TopAbs_REVERSED):
            continue  # a shaft, not a hole
        ax = cyl.Axis()
        d = np.abs([ax.Direction().X(), ax.Direction().Y(), ax.Direction().Z()])
        k = int(np.argmax(d))
        if d[k] < 0.999:
            continue
        p = np.array([ax.Location().X(), ax.Location().Y(), ax.Location().Z()]) - lo
        p[k] = size[k] / 2
        key = (round(2 * cyl.Radius(), 2), "XYZ"[k])
        c = [round(float(v), 2) for v in p]
        if all(np.linalg.norm(np.array(c) - np.array(o)) > 0.5 for o in groups.get(key, [])):
            groups.setdefault(key, []).append(c)
    return {
        "bounding_box_mm": {"x": round(box.xlen, 2), "y": round(box.ylen, 2), "z": round(box.zlen, 2)},
        "volume_mm3": round(shape.Volume(), 1),
        "through_holes_genus": genus(shape),
        "solids": len(shape.Solids()),
        "cylindrical_holes_and_bores": [{"diameter": dia, "axis": axis, "count": len(cs), "centres": cs}
                                        for (dia, axis), cs in sorted(groups.items())],
    }


def make_case(name: str, ref: cq.Workplane, d: Path) -> Case:
    """A Case whose input views are render.py renders of the reference (organiser style and framing)."""
    shape = ref.val()
    facts = facts_of(shape)
    (d / "images").mkdir(parents=True, exist_ok=True)
    (d / "facts.json").write_text(json.dumps(facts, indent=1))
    bbox = (facts["bounding_box_mm"]["x"], facts["bounding_box_mm"]["y"], facts["bounding_box_mm"]["z"])
    mesh = render.tessellate(shape)
    views = {}
    for view in render.VIEWS:
        img, _ = render.render(mesh, view, bbox)
        views[view] = d / "images" / f"{view}.png"
        img.save(views[view])
    return Case(name=name, description="", facts=facts, views=views, context=None)


def changed_views(case: Case, shots: dict) -> list[str]:
    """Axis views where the candidate render differs from the reference render (same renderer, so exact)."""
    out = []
    for view in render.AXIS_VIEWS:
        a = np.asarray(render.Image.open(case.views[view]).convert("RGB"), np.int16)
        b = np.asarray(shots[view][0].convert("RGB"), np.int16)
        if (np.abs(a - b).max(axis=2) > 30).sum() > 40:
            out.append(view)
    return out


# ---------------------------------------------------------------- run one case
def run_case(name: str, out: Path, timeout: float, workers: int) -> dict:
    build, change, what = CASES[name]
    d = out / name
    case = make_case(name, build(), d)
    step = d / "candidate.step"
    cq.exporters.export(build(**change), str(step))
    rep, scores, shots, ious = evaluate(step, case, input_masks(case))
    truth = changed_views(case, shots)
    checklist = {"targets": case.targets, "exact": features.read(case)["exact"]}

    # old: one call, 8 three-panel images, exactly like pipeline.py
    panels = {v: render.panel(p, *shots[v]) for v, p in case.views.items() if v in shots}
    t0 = time.monotonic()
    try:
        old = eyes.inspect(checklist, panels, ious, scores, timeout)
        old_err = None
    except Exception as exc:
        old, old_err = {"ok": False, "issues": []}, f"{type(exc).__name__}: {exc}"
    old_s = time.monotonic() - t0
    (d / "old.json").write_text(json.dumps({"verdict": old, "error": old_err, "seconds": old_s}, indent=1))

    # new: per view, one image per call, compared in code
    new = eyes_grid.inspect(case, shots, timeout, cache={}, workers=workers, log_dir=d)
    errors = [inv[k]["parse_error"] for inv in new["inventories"] for k in ("ref", "gen") if "parse_error" in inv[k]]
    if old_err or errors:  # do not save a result that is really a failed call
        raise RuntimeError(f"model call failed - old: {old_err}; new: {len(errors)} failed descriptions, "
                           f"first: {errors[0] if errors else None}")
    (d / "new.json").write_text(json.dumps(new, indent=1, default=str))

    def view_prec(issues, key="view"):
        vs = [i.get(key) for i in issues if isinstance(i, dict)]
        return round(sum(v in truth for v in vs) / len(vs), 2) if vs else None

    old_issues = [i for i in old.get("issues", []) if isinstance(i, dict)]
    res = {
        "case": name, "change": what, "defect": bool(change), "changed_views": truth,
        "old": {"flagged": not eyes.is_ok(old), "n": len(old_issues), "view_precision": view_prec(old_issues),
                "calls": 1, "seconds": round(old_s, 1), "error": old_err,
                "feedback": eyes.as_feedback(old) if old_issues else ""},
        "new": {"flagged": not eyes_grid.is_ok(new), "n": len(new["issues"]),
                "view_precision": view_prec(new["issues"]),
                "n_unconfirmed": sum(not i["confirmed"] for i in new["all_issues"]),
                "calls": new["calls"], "seconds": new["seconds"],
                "feedback": eyes_grid.as_feedback(new) if new["issues"] else ""},
    }
    (d / "result.json").write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- report
def report(results: list[dict], out: Path) -> str:
    def rate(rs, m, want):
        sel = [r for r in rs if r["defect"] == want]
        return f"{sum(r[m]['flagged'] for r in sel)}/{len(sel)}" if sel else "n/a"

    def mean(rs, m, k):
        vals = [r[m][k] for r in rs if r[m][k] is not None]
        return f"{np.mean(vals):.2f}" if vals else "n/a"

    lines = ["# Eyes comparison: old (eyes.py) vs grid (eyes_grid.py)", "",
             f"Model: `{config.OPENAI_MODEL}` | cases: {len(results)}", "",
             "| metric | old | new |", "|---|---|---|",
             f"| defects flagged | {rate(results, 'old', True)} | {rate(results, 'new', True)} |",
             f"| false alarms on identical parts | {rate(results, 'old', False)} | {rate(results, 'new', False)} |",
             f"| issues pointing at a view that really changed | {mean(results, 'old', 'view_precision')} | "
             f"{mean(results, 'new', 'view_precision')} |",
             f"| model calls per check (mean) | {mean(results, 'old', 'calls')} | {mean(results, 'new', 'calls')} |",
             f"| seconds per check (mean) | {mean(results, 'old', 'seconds')} | {mean(results, 'new', 'seconds')} |",
             "", "New: the first check of a part costs 12 calls (6 reference + 6 candidate); later rounds of the same "
             "part reuse the reference descriptions, so 6 calls.", "", "## Per case", ""]
    for r in results:
        lines += [f"### {r['case']} - {r['change']}", f"really changed: {', '.join(r['changed_views']) or 'nothing'}", ""]
        for m in ("old", "new"):
            x = r[m]
            head = f"**{m}**: {'flagged' if x['flagged'] else 'ok'}, {x['n']} issues, view precision {x['view_precision']}"
            head += f", {x['seconds']} s" + (f", error: {x['error']}" if x.get("error") else "")
            lines += [head, "", "```", x["feedback"] or "(no feedback)", "```", ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "compare_out")
    ap.add_argument("--only", default="", help="comma-separated case names")
    ap.add_argument("--timeout", type=float, default=config.LLM_TIMEOUT_S)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rerun", action="store_true")
    a = ap.parse_args()
    if not llm.available():
        sys.exit("Set OPENAI_BASE_URL, OPENAI_API_KEY and OPENAI_MODEL (the Brev vLLM endpoint) first.")
    try:  # fail fast instead of scoring 15 failed calls as "no issues"
        llm.chat("Answer with the single word: pong", ["ping"], timeout=60)
    except Exception as exc:
        sys.exit(f"Cannot reach the model at {__import__('os').environ.get('OPENAI_BASE_URL')}: "
                 f"{type(exc).__name__}: {exc}\nIs the Brev tunnel running (brev port-forward <instance> --port 8000:8000)?")
    names = [n for n in (a.only.split(",") if a.only else CASES) if n]
    a.out.mkdir(parents=True, exist_ok=True)
    results = []
    for n in names:
        done = a.out / n / "result.json"
        if done.exists() and not a.rerun:
            results.append(json.loads(done.read_text()))
            continue
        try:
            r = run_case(n, a.out, a.timeout, a.workers)
        except Exception:
            print(f"ERROR {n}\n{traceback.format_exc()}")
            continue
        results.append(r)
        print(f"{n:22s} old: {'FLAG' if r['old']['flagged'] else 'ok  '} n={r['old']['n']} vp={r['old']['view_precision']}"
              f" {r['old']['seconds']}s | new: {'FLAG' if r['new']['flagged'] else 'ok  '} n={r['new']['n']}"
              f" vp={r['new']['view_precision']} {r['new']['seconds']}s")
    print("\n" + report(results, a.out).split("## Per case")[0])
    print(f"Full report: {a.out / 'report.md'}")


if __name__ == "__main__":
    main()
