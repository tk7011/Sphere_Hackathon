"""Sandboxed worker: run LLM-written CadQuery code, export one solid as STEP, score it.

Runs in its own process (OpenCASCADE is not thread safe and generated code can hang or crash).

    python cad_runner.py exec  <code.py>  <case_dir> <out.stp> <overlay.png>
    python cad_runner.py score <in.stp>   <case_dir> <overlay.png>

Prints one JSON line: {"ok": bool, "score": float, "metrics": {...}, "feedback": str, "error": str}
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


def _overlay(step_path, case_dir, png_path):
    """Target silhouette vs ours for the 6 axis views: grey both, red target only, blue ours only."""
    from PIL import Image, ImageDraw
    from eval_tool import (AXIS_VIEWS, FIXED_VIEWS, _axis_px_per_mm, _same_canvas, case_views,
                           crop, image_mask, load_step, mask_iou, mesh_of, project_mask, to_facts_frame)
    from facts_tools import parse_facts
    spec = parse_facts(Path(case_dir) / "facts.json")
    mesh = mesh_of(to_facts_frame(load_step(str(step_path))))
    views = case_views(str(case_dir))
    tiles, ious = [], {}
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
        im = Image.fromarray(rgb)
        im.thumbnail((360, 360))
        tile = Image.new("RGB", (380, 400), "white")
        tile.paste(im, (10, 30))
        ImageDraw.Draw(tile).text((10, 8), f"{name}  IoU {ious[name]:.2f}", fill="black")
        tiles.append(tile)
    if tiles:
        sheet = Image.new("RGB", (380 * 3, 400 * ((len(tiles) + 2) // 3)), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 3) * 380, (i // 3) * 400))
        sheet.save(png_path)
    return ious


def _feedback(shape, r, spec, ious):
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
    return "\n".join(lines)


def _score(step_path, case_dir, png_path):
    from eval_tool import evaluate_case, load_step
    from facts_tools import parse_facts
    from run_checks import harshest_score
    r = evaluate_case(str(step_path), str(case_dir))
    score, picked = harshest_score(r)
    ious = _overlay(step_path, case_dir, png_path)
    spec = parse_facts(Path(case_dir) / "facts.json")
    fb = _feedback(load_step(str(step_path)), r, spec, ious)
    metrics = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
    if r.get("valid", 1.0) == 0.0:
        from eval_tool import mesh_of, to_facts_frame
        shp = load_step(str(step_path))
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
    return score, metrics, fb


def main():
    mode = sys.argv[1]
    try:
        if mode == "exec":
            code_path, case_dir, out_step, png = sys.argv[2:6]
            import cadquery as cq
            ns = {"__name__": "__cad__"}
            exec(compile(Path(code_path).read_text(), "generated.py", "exec"), ns)
            if "result" not in ns:
                raise NameError("the script must assign the final solid to a variable named `result`")
            shape = _to_single_solid(ns["result"])
            cq.exporters.export(cq.Workplane().add(shape), out_step, exportType="STEP")
            step = out_step
        elif mode == "score":
            step, case_dir, png = sys.argv[2:5]
        else:
            raise SystemExit(f"unknown mode {mode}")
        score, metrics, fb = _score(step, case_dir, png)
        out = {"ok": True, "score": score, "metrics": metrics, "feedback": fb}
    except BaseException as e:  # noqa: BLE001  report everything, including SystemExit from the code
        tb = traceback.format_exc()
        out = {"ok": False, "score": 0.0, "error": f"{type(e).__name__}: {e}\n{tb[-2500:]}"}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
