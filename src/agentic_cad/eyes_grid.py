"""Stage 6 (grid variant): per-view, one-image-per-call feature inventories compared in code.

Why: in one call with reference and candidate side by side, the VLM tends to describe the reference and copy that
description onto the candidate, so it misses what is absent. Here every image is described alone on a labelled
mm grid, and plain code compares the two inventories. An issue seen in two views at the same 3D spot is
"confirmed"; only confirmed issues go to the coder by default.

Same verdict shape as eyes.py, so the pipeline can switch with one call:
    verdict = eyes_grid.inspect(case, shots, timeout, cache)   # instead of eyes.inspect(...)
    eyes_grid.is_ok(verdict), eyes_grid.as_feedback(verdict)
"""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import llm, render
from .io import Case

VIEWS = render.AXIS_VIEWS  # the six axis views; the isometric ones have no metric grid
CELLS_ACROSS = 12  # grid cells across the longest side of the part's projected box
MAX_SIDE_CELLS = 4  # a 'slot' or 'boss' bigger than this is overall shape, which the model describes unreliably

SYSTEM = ("You describe one orthographic view of a CAD part precisely. Only report what you can see in this one image. "
          "Answer with one JSON object only, no prose.")


# ---------------------------------------------------------------- grid
def cell_mm(view: str, bbox) -> float:
    """Cell size in mm: a round number so that the part spans about CELLS_ACROSS cells in this view."""
    right, up, _ = render.camera(view)
    span = max(abs(np.array(bbox) @ np.abs(right)), abs(np.array(bbox) @ np.abs(up)))
    raw = span / CELLS_ACROSS
    for nice in (1, 2, 2.5, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if nice >= raw:
            return float(nice)
    return float(round(raw, -2))


def _col_name(c: int) -> str:
    return chr(65 + c) if c < 26 else "A" + chr(65 + c - 26)


def draw_grid(img: Image.Image, view: str, bbox, step_mm: float) -> tuple[Image.Image, dict]:
    """Labelled grid in mm, centred on the part's bounding-box centre (= image centre in render.py framing).
    Grid lines are offset by half a cell so features on the symmetry axes sit in a cell centre, not on a line.
    Returns the image and {cell: (u_mm, v_mm)} of every labelled cell centre, u = image right, v = image up."""
    img = img.convert("RGBA")
    W, H = img.size
    scale = render.px_per_mm(view, bbox, W)
    step = step_mm * scale
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, W // 60))
    except OSError:
        font = ImageFont.load_default()
    ox, oy = W / 2, H / 2
    n = int(np.ceil(W / 2 / step)) + 1
    xs = [x for x in (ox - step / 2 + k * step for k in range(-n, n + 1)) if -step < x < W + step]
    ys = [y for y in (oy - step / 2 + k * step for k in range(-n, n + 1)) if -step < y < H + step]
    for x in xs:
        d.line([(x, 0), (x, H)], fill=(255, 0, 0, 110), width=1)
    for y in ys:
        d.line([(0, y), (W, y)], fill=(255, 0, 0, 110), width=1)
    cells = {}
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            cx, cy = xs[c] + step / 2, ys[r] + step / 2
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            name = f"{_col_name(c)}{r + 1}"
            d.text((max(xs[c], 0) + 3, max(ys[r], 0) + 2), name, fill=(200, 0, 0, 200), font=font)
            cells[name] = (round((cx - ox) / scale, 1), round((oy - cy) / scale, 1))
    return Image.alpha_composite(img, ov).convert("RGB"), cells


# ---------------------------------------------------------------- describe (one image per call)
def describe(view: str, img: Image.Image, step_mm: float, timeout: float) -> dict:
    right, up, _ = render.camera(view)
    axes = ", ".join(f"{name} = {'+-'[int(v[np.argmax(np.abs(v))] < 0)]}{'XYZ'[int(np.argmax(np.abs(v)))]}"
                     for name, v in (("image right", right), ("image up", up)))
    prompt = (
        f"This is the {view} orthographic view of a CAD part ({axes}), drawn on a labelled grid "
        f"({step_mm:g} mm per cell, the label sits in each cell's top-left corner).\n"
        "List: every hole/circle (cell of its centre, diameter in cells), every small slot or cut-out (cells it covers, "
        f"at most ~{MAX_SIDE_CELLS} cells), every small protrusion/boss (cells, at most ~{MAX_SIDE_CELLS} cells; do NOT list "
        "the main body or large walls), and the outline extent (leftmost/rightmost column, top/bottom row).\n"
        "Use empty lists when a feature type is absent. Never copy cells from this instruction; every cell you write "
        "must come from the image.\n"
        'Return ONLY JSON with this shape (<...> are placeholders): '
        '{"holes": [{"center": "<cell>", "diameter_cells": <number>}], "slots": [{"cells": ["<cell>", "..."]}], '
        '"bosses": [{"cells": ["<cell>"]}], '
        '"extent": {"left": "<column letter>", "right": "<column letter>", "top": <row>, "bottom": <row>}}'
    )
    try:
        return llm.chat_json(SYSTEM, [prompt, llm.image(img, max_px=1024)], timeout=timeout)
    except Exception as exc:  # one bad view must not sink the check
        return {"parse_error": f"{type(exc).__name__}: {exc}"[:300]}


# ---------------------------------------------------------------- compare (code, no model)
def _cell_xy(cell):
    m = re.fullmatch(r"([A-Z]+)(\d+)", str(cell or "").strip().upper())
    if not m:
        return None
    col = 0
    for ch in m.group(1):
        col = col * 26 + (ord(ch) - 64)
    return col - 1, int(m.group(2))


def _near(c1, c2, tol=1):
    a, b = _cell_xy(c1), _cell_xy(c2)
    return a is not None and b is not None and abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def _match(ref_list, gen_list, key, kind, size_tol=0.3):
    issues, used = [], set()

    def cells_of(f):
        c = f.get(key)
        return c if isinstance(c, list) else [c]

    for rf in ref_list:
        rc = cells_of(rf)
        best = next((j for j, gf in enumerate(gen_list)
                     if j not in used and any(_near(a, b) for a in rc for b in cells_of(gf))), None)
        if best is None:
            issues.append({"cell": rc[0], "cells": rc, "type": "missing", "kind": kind,
                           "description": f"{kind} at {', '.join(map(str, rc))} is missing"})
            continue
        used.add(best)
        gf = gen_list[best]
        try:
            d_ref, d_gen = float(rf["diameter_cells"]), float(gf["diameter_cells"])
        except (KeyError, TypeError, ValueError):
            d_ref = d_gen = None
        if d_ref is not None and abs(d_ref - d_gen) > max(size_tol, 0.35 * d_ref):
            issues.append({"cell": rc[0], "cells": rc, "type": "wrong_size", "kind": kind,
                           "description": f"{kind} at {rc[0]}: diameter ~{d_gen} cells, expected ~{d_ref}"})
        a, b = _cell_xy(rc[0]), _cell_xy(cells_of(gf)[0])
        big = (d_ref or 0) >= 1.5 or (d_gen or 0) >= 1.5
        shift = max(abs(a[0] - b[0]), abs(a[1] - b[1])) if a and b else 0
        if key == "center" and shift >= (2 if big else 1):
            issues.append({"cell": rc[0], "cells": [rc[0], cells_of(gf)[0]], "type": "wrong_position", "kind": kind,
                           "confidence": "high" if shift >= 2 else "low",
                           "description": f"{kind} expected at {rc[0]}, found at {cells_of(gf)[0]}"})
    for j, gf in enumerate(gen_list):
        if j not in used:
            gc = cells_of(gf)
            issues.append({"cell": gc[0], "cells": gc, "type": "extra", "kind": kind,
                           "description": f"unexpected {kind} at {', '.join(map(str, gc))}"})
    # missing + extra of the same kind close together = the feature moved
    merged, taken = [], set()
    for i, a in enumerate(issues):
        if i in taken or a["type"] != "missing":
            continue
        for j, b in enumerate(issues):
            if j not in taken and j != i and b["type"] == "extra" and _near(a["cell"], b["cell"], tol=3):
                merged.append({"cell": a["cell"], "cells": [a["cell"], b["cell"]], "type": "wrong_position",
                               "kind": kind, "confidence": "high",
                               "description": f"{kind} moved: expected at {a['cell']}, found at {b['cell']}"})
                taken.update({i, j})
                break
    return merged + [x for k, x in enumerate(issues) if k not in taken]


def compare(ref_inv: dict, gen_inv: dict) -> list[dict]:
    if "parse_error" in ref_inv or "parse_error" in gen_inv:
        return []  # no description, no claim

    def small(lst):
        return [f for f in (lst or []) if isinstance(f, dict) and isinstance(f.get("cells"), list)
                and 0 < len(f["cells"]) <= MAX_SIDE_CELLS]

    holes = lambda inv: [h for h in (inv.get("holes") or []) if isinstance(h, dict) and h.get("center")]
    issues = _match(holes(ref_inv), holes(gen_inv), "center", "hole")
    issues += _match(small(ref_inv.get("slots")), small(gen_inv.get("slots")), "cells", "slot/cut-out")
    issues += _match(small(ref_inv.get("bosses")), small(gen_inv.get("bosses")), "cells", "boss/protrusion")

    # the same opening called 'hole' in one image and 'slot' in the other is a naming difference, not a defect
    drop = set()
    for i, a in enumerate(issues):
        if a["type"] != "missing" or a["kind"] == "boss/protrusion":
            continue
        for j, b in enumerate(issues):
            if (j not in drop and b["type"] == "extra" and b["kind"] not in (a["kind"], "boss/protrusion")
                    and any(_near(x, y) for x in a["cells"] for y in b["cells"])):
                drop.update({i, j})
                break
    issues = [x for k, x in enumerate(issues) if k not in drop]

    re_, ge = ref_inv.get("extent") or {}, gen_inv.get("extent") or {}
    for side in ("left", "right", "top", "bottom"):
        r, g = re_.get(side), ge.get(side)
        rv = (_cell_xy(f"{r}1") or (None,))[0] if side in ("left", "right") else (int(r) if str(r).isdigit() else None)
        gv = (_cell_xy(f"{g}1") or (None,))[0] if side in ("left", "right") else (int(g) if str(g).isdigit() else None)
        if rv is not None and gv is not None and abs(rv - gv) > 1:
            cell = f"{r}{re_.get('top')}" if side in ("left", "right") else f"{re_.get('left')}{r}"
            issues.append({"cell": cell, "cells": [cell], "type": "wrong_size", "kind": "outline",
                           "confidence": "low", "description": f"outline {side} edge at {g}, expected {r}"})

    by_cell, out = {}, []  # one issue per feature
    for i in issues:
        k = i.get("cell")
        if k and k in by_cell:
            m = by_cell[k]
            m["type"] = m["type"] if m["type"] == i["type"] else f'{m["type"]}+{i["type"]}'
            m["description"] += "; " + i["description"].split(": ", 1)[-1]
            m["cells"] = list(dict.fromkeys(m["cells"] + i["cells"]))
        else:
            by_cell[k] = dict(i)
            out.append(by_cell[k])
    return out


def _world(view: str, uv) -> dict:
    """View-plane (u, v) in mm from the bbox centre -> {axis index: coordinate} for the two axes the view shows."""
    right, up, _ = render.camera(view)
    out = {}
    for vec, val in ((right, uv[0]), (up, uv[1])):
        k = int(np.argmax(np.abs(vec)))
        out[k] = val * np.sign(vec[k])
    return out


def confirm(issues: list[dict], tol_cells: float = 1.5) -> None:
    """confirmed=True when another view reports the same kind of problem at the same 3D spot."""
    group = lambda t: "shape" if t.split("+")[0] in ("missing", "extra") else t.split("+")[0]
    for a in issues:
        a["confirmed"] = False
        if "mm" not in a:
            continue
        wa = _world(a["view"], a["mm"])
        for b in issues:
            if b is a or b["view"] == a["view"] or "mm" not in b or group(a["type"]) != group(b["type"]):
                continue
            wb = _world(b["view"], b["mm"])
            tol = tol_cells * max(a["cell_mm"], b["cell_mm"])
            shared = set(wa) & set(wb)
            if shared and all(abs(wa[k] - wb[k]) <= tol for k in shared):
                a["confirmed"] = True
                break


# ---------------------------------------------------------------- the check
def inspect(case: Case, shots: dict, timeout: float, cache: dict | None = None, workers: int = 6,
            log_dir: Path | None = None) -> dict:
    """case.views: input pngs; shots: {view: (image, mask)} from render.render. `cache` keeps the reference
    inventories between rounds (pass the same dict every round of a part). Returns an eyes-style verdict plus
    'all_issues' (incl. unconfirmed) and 'inventories' for logging."""
    cache = {} if cache is None else cache
    t0 = time.monotonic()
    views = [v for v in VIEWS if v in case.views and v in shots]
    calls = 0

    def one(view):
        nonlocal calls
        step = cell_mm(view, case.bbox)
        ref_img, cells = draw_grid(Image.open(case.views[view]).convert("RGB").resize(shots[view][0].size),
                                   view, case.bbox, step)
        gen_img, _ = draw_grid(shots[view][0], view, case.bbox, step)
        if log_dir:
            ref_img.save(log_dir / f"grid_ref_{view}.png")
            gen_img.save(log_dir / f"grid_gen_{view}.png")
        left = max(1.0, timeout - (time.monotonic() - t0))
        if view not in cache:
            cache[view] = describe(view, ref_img, step, left)
            calls += 1
        gen_inv = describe(view, gen_img, step, left)
        calls += 1
        found = compare(cache[view], gen_inv)
        for i in found:
            i["view"], i["cell_mm"] = view, step
            if i.get("cell") in cells:
                i["mm"] = cells[i["cell"]]
        return found, {"view": view, "ref": cache[view], "gen": gen_inv}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, views))
    issues = [i for found, _ in results for i in found]
    confirm(issues)
    good = [i for i in issues if i["confirmed"]]
    verdict_issues = [{"view": i["view"], "feature": i["kind"], "problem": i["description"] + f" (grid cell {i['cell']}, "
                       f"{i['cell_mm']:g} mm cells)", "fix": _fix_hint(i), "confirmed": True} for i in good]
    return {"ok": not good, "issues": verdict_issues, "all_issues": issues,
            "inventories": [inv for _, inv in results], "calls": calls,
            "seconds": round(time.monotonic() - t0, 1)}


def _fix_hint(i: dict) -> str:
    if "mm" not in i:
        return "check this feature against the reference view"
    u, v = i["mm"]
    w = _world(i["view"], (u, v))
    at = ", ".join(f"{'XYZ'[k]}={val:+.0f} mm" for k, val in sorted(w.items()))
    verb = {"missing": "add the missing", "extra": "remove the extra", "wrong_size": "resize the",
            "wrong_position": "move the"}.get(i["type"].split("+")[0], "fix the")
    return f"{verb} {i['kind']} near {at} from the bounding-box centre"


def is_ok(verdict: dict) -> bool:
    return bool(verdict.get("ok")) or not verdict.get("issues")


def as_feedback(verdict: dict) -> str:
    lines = [f"- [{i.get('view')}] {i.get('feature')}: {i.get('problem')} -> {i.get('fix')}"
             for i in verdict.get("issues", [])[:8] if isinstance(i, dict)]
    return ("Visual check against the reference views (each issue seen in two views). "
            "Fix only these, keep everything else unchanged:\n" + "\n".join(lines))
