"""Sandboxed worker: run LLM-written CadQuery code, export one solid as STEP, score it.

Runs in its own process (OpenCASCADE is not thread safe and generated code can hang or crash).

    python cad_runner.py exec  <code.py>  <case_dir> <out.stp> <overlay.png> [<seed_hull.stp>]
    python cad_runner.py score <in.stp>   <case_dir> <overlay.png>
    python cad_runner.py hull  <case_dir> <out.stp>  <overlay.png>   (visual-hull seed, scored)

Prints one JSON line: {"ok": bool, "score": float (harshest), "rank": float (harshest + 0.05*smooth),
                      "metrics": {...}, "feedback": str, "error": str}
"""
import json
import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _to_single_solid(obj):
    import cadquery as cq
    if isinstance(obj, cq.Workplane):
        vals = [v for v in obj.vals() if isinstance(v, cq.Shape)]
        if not vals:
            raise ValueError("`result` Workplane holds no shapes")
        obj = vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    if isinstance(obj, cq.Assembly):
        obj = obj.toCompound()
    if not isinstance(obj, cq.Shape):
        raise TypeError(f"`result` must be a cadquery Workplane or Shape, got {type(obj).__name__}")
    solids = obj.Solids()
    if not solids:
        raise ValueError("`result` contains no solid (only faces/wires?)")
    shape = solids[0]
    for s in solids[1:]:
        shape = shape.fuse(s)
    shape = shape.clean()
    solids = shape.Solids()
    if len(solids) > 1:  # disjoint bodies: keep the biggest, the scorer wants one solid
        shape = max(solids, key=lambda s: s.Volume())
    else:
        shape = solids[0]
    if not shape.isValid():  # cheap automatic repair before giving the model a 0
        try:
            fixed = shape.fix()
            fixed_solids = fixed.Solids()
            if fixed_solids:
                fixed = max(fixed_solids, key=lambda s: s.Volume())
                if fixed.isValid() and fixed.Volume() > 0:
                    shape = fixed
        except Exception:  # noqa: BLE001
            pass
    if shape.Volume() <= 0:
        raise ValueError("solid has zero or negative volume (inside-out?)")
    return shape



AXIS_NAMES = "XYZ"
TEXT_VIEWS = ("front", "top", "right")  # one per axis: the other three are mirror images


def _axis_map(vec, extent, ppm, image_up):
    """(axis name, function pixel -> mm in the part frame) for one image direction.
    Masks are cropped to the part's extent: column 0 is the minimum along `u`, row 0 the maximum
    along `v` (image up)."""
    a = int(np.argmax(np.abs(vec)))
    sign = np.sign(vec[a])
    L = extent[a]
    if not image_up:   # columns: pixel 0 at the low end of +u
        f = (lambda px: px / ppm) if sign > 0 else (lambda px: L - px / ppm)
    else:              # rows: pixel 0 at the high end of +v
        f = (lambda px: L - px / ppm) if sign > 0 else (lambda px: px / ppm)
    return AXIS_NAMES[a], f


def _nice_step(length_mm, target_lines=8):
    raw = length_mm / target_lines
    for st in (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500):
        if st >= raw:
            return st
    return 1000


def _regions(mask, name, ppm, bbox, kind, min_frac):
    """Largest connected regions of `mask` as text with mm ranges in the part frame."""
    from scipy import ndimage
    from eval_tool import FIXED_VIEWS
    u = np.array(FIXED_VIEWS[name]["u"], float); v = np.array(FIXED_VIEWS[name]["v"], float)
    an_u, fu = _axis_map(u, bbox, ppm, False)
    an_v, fv = _axis_map(v, bbox, ppm, True)
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    out = []
    for i in np.argsort(sizes)[::-1][:3]:
        if sizes[i] < min_frac:
            break
        ys, xs = np.where(lab == i + 1)
        u0, u1 = sorted((max(0.0, fu(xs.min())), max(0.0, fu(xs.max() + 1))))
        v0, v1 = sorted((max(0.0, fv(ys.min())), max(0.0, fv(ys.max() + 1))))
        out.append(f"{kind} {an_u} {u0:.0f}-{u1:.0f}, {an_v} {v0:.0f}-{v1:.0f} mm "
                   f"(~{sizes[i] / ppm ** 2:.0f} mm2)")
    return out


def _overlay(step_path, case_dir, png_path):
    """Target silhouette vs ours for the 6 axis views: grey both, red target only, blue ours only."""
    from PIL import Image, ImageDraw
    from eval_tool import (AXIS_VIEWS, FIXED_VIEWS, _axis_px_per_mm, _same_canvas, case_views,
                           crop, image_mask, load_step, mask_iou, mesh_of, project_mask, to_facts_frame)
    from facts_tools import parse_facts
    spec = parse_facts(Path(case_dir) / "facts.json")
    mesh = mesh_of(to_facts_frame(load_step(str(step_path))))
    views = case_views(str(case_dir))
    tiles, ious, regions = [], {}, {}
    for name in AXIS_VIEWS:
        if name not in views:
            continue
        target = image_mask(views[name])
        ppm = _axis_px_per_mm(FIXED_VIEWS[name], target, spec["bbox"])
        ours = crop(project_mask(mesh, FIXED_VIEWS[name], px_per_mm=ppm))
        ious[name] = round(mask_iou(ours, target), 3)
        A, B = _same_canvas(ours, target)
        rgb = np.full(A.shape + (3,), 255, np.uint8)
        rgb[A & B] = (150, 150, 150)
        rgb[B & ~A] = (220, 40, 40)
        rgb[A & ~B] = (40, 90, 230)
        if name in TEXT_VIEWS:
            min_px = 0.005 * max(B.sum(), 1)
            regions[name] = (_regions(B & ~A, name, ppm, spec["bbox"], "MISSING (red)", min_px)
                             + _regions(A & ~B, name, ppm, spec["bbox"], "EXTRA (blue)", min_px))
        im = Image.fromarray(rgb)
        im.thumbnail((360, 360))
        k = im.width / A.shape[1]
        tile = Image.new("RGB", (400, 420), "white")
        ox, oy = 34, 30
        tile.paste(im, (ox, oy))
        d = ImageDraw.Draw(tile)
        # mm grid in the part frame (bbox min corner at the origin), labelled on two edges
        uvec = np.array(FIXED_VIEWS[name]["u"], float); vvec = np.array(FIXED_VIEWS[name]["v"], float)
        an_u, fu = _axis_map(uvec, spec["bbox"], ppm, False)
        an_v, fv = _axis_map(vvec, spec["bbox"], ppm, True)
        Lu = spec["bbox"][int(np.argmax(np.abs(uvec)))]; Lv = spec["bbox"][int(np.argmax(np.abs(vvec)))]
        st = _nice_step(max(Lu, Lv))
        for mm in np.arange(0, Lu + 1e-6, st):
            px = (mm if uvec[np.argmax(np.abs(uvec))] > 0 else Lu - mm) * ppm * k
            x = ox + px
            if ox <= x <= ox + im.width:
                d.line([(x, oy), (x, oy + im.height)], fill=(0, 170, 0), width=1)
                d.text((x - 6, oy + im.height + 3), f"{mm:g}", fill=(0, 120, 0))
        for mm in np.arange(0, Lv + 1e-6, st):
            py = (Lv - mm if vvec[np.argmax(np.abs(vvec))] > 0 else mm) * ppm * k
            y = oy + py
            if oy <= y <= oy + im.height:
                d.line([(ox, y), (ox + im.width, y)], fill=(0, 170, 0), width=1)
                d.text((2, y - 6), f"{mm:g}", fill=(0, 120, 0))
        su = "" if uvec[np.argmax(np.abs(uvec))] > 0 else "-"
        sv = "" if vvec[np.argmax(np.abs(vvec))] > 0 else "-"
        d.text((ox, 8), f"{name}  IoU {ious[name]:.2f}   grid {st:g} mm: {su}{an_u} right, {sv}{an_v} up",
               fill="black")
        tiles.append(tile)
    if tiles:
        sheet = Image.new("RGB", (400 * 3, 420 * ((len(tiles) + 2) // 3)), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 3) * 400, (i // 3) * 420))
        sheet.save(png_path)
    return ious, regions


def _feedback(shape, r, spec, ious, regions=None):
    from eval_tool import cylinders_of, match_groups, to_facts_frame
    bb = to_facts_frame(shape).BoundingBox()
    size = float(np.linalg.norm(spec["bbox"]))
    lines = [
        f"bbox (x,y,z) ours {bb.xlen:.2f}, {bb.ylen:.2f}, {bb.zlen:.2f} | target "
        f"{spec['bbox'][0]:.2f}, {spec['bbox'][1]:.2f}, {spec['bbox'][2]:.2f}",
        f"volume ours {shape.Volume():.1f} | target {spec['volume']:.1f} mm3",
        f"surface area ours {shape.Area():.1f} | target {spec['area']:.1f} mm2",
        f"through-hole genus ours {r.get('genus')} | target {spec['genus']}",
        f"silhouette IoU per view: {ious}",
    ]
    g, tg = r.get("genus"), spec["genus"]
    if g is None:
        lines.append("!! GENUS UNMEASURABLE: the solid is not watertight (self-touching faces, zero-thickness "
                     "walls or open seams). This alone scores 0 on the hole check (20 % of the score). "
                     "Make every boolean overlap by >= 0.1 mm and avoid faces that just touch.")
    elif g != tg:
        lines.append(f"!! GENUS WRONG ({g} vs {tg}): worth 20 % of the score, pass/fail. "
                     + (f"You have {g - tg} through-passage(s) too many: a blind hole or pocket goes too deep, "
                        "a cutter pokes out the far side, or two cavities/holes meet inside the part."
                        if g > tg else
                        f"You are missing {tg - g} through-passage(s): a through-hole stops short (make the "
                        "cutter longer than the part), or two holes that should form one passage do not meet."))
    cyls = cylinders_of(to_facts_frame(shape))
    miss = []
    for g in spec["holes"]:
        pos, _ = match_groups(cyls, [g], size)
        if pos < 1.0:
            ax = tuple(round(a, 2) for a in g["axis"])
            miss.append(f"  hole d={g['diameter']} axis={ax} centres={g['centres']} -> "
                        f"{pos * 100:.0f}% reproduced")
    for g in spec["bosses"]:
        pos, _ = match_groups(cyls, [g], size)
        if pos < 1.0:
            ax = tuple(round(a, 2) for a in g["axis"])
            miss.append(f"  shaft/boss d={g['diameter']} axis={ax} centres={g['centres']} -> "
                        f"{pos * 100:.0f}% reproduced")
    if miss:
        lines.append("cylinders from facts.json NOT matched (diameter within 1 %, axis parallel, "
                     "centre on our axis; positions are from the bbox min corner):")
        lines += miss
    if regions:
        rl = [f"  {v} view: " + "; ".join(items) for v, items in regions.items() if items]
        if rl:
            lines.append("Where the silhouettes differ (largest regions, mm from the bbox min corner, "
                         "same frame as facts.json; fix these first):")
            lines += rl
    return "\n".join(lines)


def _score(step_path, case_dir, png_path):
    from eval_tool import evaluate_case, load_step
    from facts_tools import parse_facts
    from run_checks import harshest_score
    r = evaluate_case(str(step_path), str(case_dir))
    score, picked = harshest_score(r)
    ious, regions = _overlay(step_path, case_dir, png_path)
    spec = parse_facts(Path(case_dir) / "facts.json")
    shape = load_step(str(step_path))
    fb = _feedback(shape, r, spec, ious, regions)
    # Smooth tie-breaker: "harshest" (r=0.95 with the official leaderboard) has cliffs, e.g. volume
    # and area score 0 until within 20 %, so progress from 67 % to 30 % off is invisible. `rank`
    # adds a small continuous term so the loop and main.py can still tell better from worse.
    vol_r, area_r = shape.Volume() / spec["volume"], shape.Area() / spec["area"]
    # Totals get a small weight: they can be matched with misplaced material (seen on test_case_6).
    # Where-the-material-is signals (silhouettes, contours, IoU estimate) dominate.
    smooth = float(np.average(
        [max(0.0, 1 - abs(vol_r - 1)), max(0.0, 1 - abs(area_r - 1)),
         r.get("V4_iou_estimate", 0.0), r.get("S2_contour", 0.0), r.get("V3_silhouette_iou", 0.0)],
        weights=[0.5, 0.5, 1.0, 1.5, 1.5]))
    rank = (score + 0.05 * smooth) if r.get("valid", 0.0) else 0.0
    cliff = []
    for label, ratio, what in (("VOLUME", vol_r, "material"), ("SURFACE AREA", area_r, "surface")):
        if abs(ratio - 1) > 0.2:
            cliff.append(f"{label} is {abs(ratio - 1) * 100:.0f}% too {'HIGH' if ratio > 1 else 'LOW'} "
                         f"(ours/target = {ratio:.2f}); it scores 0 until within 20%. Do NOT tune a "
                         f"dimension or add hidden cavities to match the total: a wrong or missing "
                         f"FEATURE is the cause. "
                         + {("material", True): "look for extra material: BLUE regions, and pockets, recesses "
                            "or bores the brief describes that you have not cut yet.",
                            ("material", False): "add the missing material (RED regions).",
                            ("surface", True): "too much surface: extra or oversized features, ribs, or "
                            "needlessly fragmented geometry.",
                            ("surface", False): "missing surface: usually internal cavities, pockets, "
                            "ribs, fins or holes the brief describes but you did not model (cutting a "
                            "cavity lowers volume AND raises area)."}[(what, ratio > 1)])
    if cliff:
        fb = "TOP PRIORITY:\n- " + "\n- ".join(cliff) + "\n\n" + fb
    metrics = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
    metrics["rank"] = round(rank, 4)
    if r.get("valid", 1.0) == 0.0:
        from eval_tool import mesh_of, to_facts_frame
        shp = shape
        watertight = mesh_of(to_facts_frame(shp)).is_watertight
        fb += ("\n\n*** SCORE IS 0 BECAUSE THE PART IS INVALID, NOT BECAUSE OF ITS SHAPE ***\n"
               f"solids={len(shp.Solids())} (must be 1), BRep isValid={shp.isValid()}, "
               f"mesh watertight={watertight}.\n"
               "Typical causes: a fillet/chamfer or boolean that produced a broken solid, faces that "
               "only touch along an edge or point, zero-thickness walls, coplanar/tangent cut faces. "
               "Fix: make cutters overshoot by 0.5-1 mm, avoid exactly tangent/coincident geometry, "
               "remove or shrink the fillets that break validity (check shape.isValid() after each "
               "fillet in your try/except and revert if False), and union all bodies into one solid.")
    fb += f"\nproxy score {score:.3f}; weakest metric per family: {picked}"
    return score, rank, metrics, fb


def main():
    mode = sys.argv[1]
    try:
        if mode == "exec":
            code_path, case_dir, out_step, png = sys.argv[2:6]
            import cadquery as cq
            ns = {"__name__": "__cad__"}
            import skills  # preloaded helpers: cyl, safe_*, polar_array, facts_holes, ...
            from facts_tools import parse_facts
            skills._SPEC = parse_facts(Path(case_dir) / "facts.json")
            skills.SKIPPED.clear()
            ns.update({k: getattr(skills, k) for k in skills.__all__})
            if len(sys.argv) > 6:  # hull chain: the visual hull is predefined as `hull`
                from eval_tool import load_step, to_facts_frame
                ns["hull"] = to_facts_frame(load_step(sys.argv[6]))
            exec(compile(Path(code_path).read_text(encoding="utf-8"), "generated.py", "exec"), ns)
            if "result" not in ns:
                raise NameError("the script must assign the final solid to a variable named `result`")
            shape = _to_single_solid(ns["result"])
            cq.exporters.export(cq.Workplane().add(shape), out_step, exportType="STEP")
            step = out_step
        elif mode == "hull":
            case_dir, out_step, png = sys.argv[2:5]
            from lazy_coder import candidates, export_step
            pick = next((shp for label, shp in candidates(case_dir) if label.startswith("hull")), None)
            if pick is None:
                raise ValueError("no usable visual hull for this case")
            export_step(pick, out_step)
            step = out_step
        elif mode == "score":
            step, case_dir, png = sys.argv[2:5]
        else:
            raise SystemExit(f"unknown mode {mode}")
        score, rank, metrics, fb = _score(step, case_dir, png)
        if mode == "exec":
            import skills
            if skills.SKIPPED:
                notes = list(dict.fromkeys(skills.SKIPPED))[:15]
                fb += "\n\nSkill operations that were SKIPPED (fix or model these yourself):\n- " + "\n- ".join(notes)
        out = {"ok": True, "score": score, "rank": rank, "metrics": metrics, "feedback": fb}
    except BaseException as e:  # noqa: BLE001  report everything, including SystemExit from the code
        tb = traceback.format_exc()
        out = {"ok": False, "score": 0.0, "error": f"{type(e).__name__}: {e}\n{tb[-2500:]}"}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
