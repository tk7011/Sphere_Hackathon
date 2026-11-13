"""Tools for the Sphere Forge facts JSON.

parse_facts(path)              -> clean spec dict (axes as unit vectors)
checklist(spec)                -> yes/no checklist for the Eyes and the gates
measure_part(shape)            -> the same facts, measured on our CadQuery shape
facts_score(measured, spec)    -> 0..1 proxy score per component + total
add_bosses / cut_holes         -> place the listed cylinders exactly
build_from_facts(spec, base)   -> base body (optional) + bosses + holes, moved to the facts frame
"""
import json
import math
import re

import cadquery as cq
import numpy as np
import trimesh

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _parse_axis(axis):
    if axis in AXES:
        return AXES[axis]
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", str(axis))]
    if len(nums) != 3:
        raise ValueError(f"Cannot parse axis: {axis!r}")
    v = np.array(nums, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError(f"Zero axis: {axis!r}")
    return tuple((v / n).tolist())


def _parse_cylinders(groups):
    out = []
    for g in groups or []:
        lengths = [float(x) for x in g.get("lengths", [])]
        out.append({
            "diameter": float(g["diameter"]),
            "axis": _parse_axis(g["axis"]),
            "count": int(g.get("count", len(g.get("centres", [])))),
            "length": max(lengths) if lengths else None,
            "lengths": lengths,
            "centres": [tuple(float(c) for c in p) for p in g.get("centres", [])],
            "missing_centres": int(g.get("more_not_listed", 0)),
        })
    return out


def parse_facts(path):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    bb = raw["bounding_box_mm"]
    return {
        "bbox": (float(bb["x"]), float(bb["y"]), float(bb["z"])),
        "volume": float(raw["volume_mm3"]),
        "area": float(raw["surface_area_mm2"]),
        "solids": int(raw.get("solids", 1)),
        "genus": int(raw.get("through_holes_genus", 0)),
        "faces": int(raw.get("faces", 0)),
        "edges": int(raw.get("edges", 0)),
        "face_types": {k.upper(): int(v) for k, v in raw.get("face_types", {}).items()},
        "holes": _parse_cylinders(raw.get("cylindrical_holes_and_bores")),
        "bosses": _parse_cylinders(raw.get("cylindrical_shafts_and_bosses")),
        "arcs": raw.get("partial_cylinders_arcs", []),
        "fillets": raw.get("fillets_rounds_from_cylinders", []),
        "torus_fillets": {float(k): int(v) for k, v in raw.get("fillets_from_tori_minor_radii", {}).items()},
        "cones": {float(k): int(v) for k, v in raw.get("cones_half_angle_deg", {}).items()},
    }


def checklist(spec):
    items = [
        f"Exactly {spec['solids']} solid",
        f"Bounding box {spec['bbox'][0]:.2f} x {spec['bbox'][1]:.2f} x {spec['bbox'][2]:.2f} mm (X x Y x Z)",
        f"Volume {spec['volume']:.0f} mm3",
        f"Through-hole genus {spec['genus']}",
    ]
    for h in spec["holes"]:
        items.append(f"{h['count']} hole(s) diameter {h['diameter']} mm along {h['axis']}, length {h['length']} mm")
    for b in spec["bosses"]:
        items.append(f"{b['count']} shaft/boss(es) diameter {b['diameter']} mm along {b['axis']}")
    for c, n in spec["cones"].items():
        items.append(f"{n} conical face(s) with half angle {c} deg")
    return items


def measure_part(shape, tol=0.2):
    """Measure a cq.Shape or cq.Workplane in the same terms as the facts JSON."""
    if isinstance(shape, cq.Workplane):
        shape = shape.val()
    bb = shape.BoundingBox()
    face_types = {}
    faces = shape.Faces()
    for f in faces:
        t = f.geomType().upper()
        face_types[t] = face_types.get(t, 0) + 1
    verts, tris = shape.tessellate(tol)
    mesh = trimesh.Trimesh(
        vertices=np.array([(v.x, v.y, v.z) for v in verts]),
        faces=np.array(tris), process=True)
    mesh.merge_vertices()
    genus = None
    if mesh.is_watertight:
        genus = int(round((2 - mesh.euler_number) / 2))
    return {
        "bbox": (bb.xlen, bb.ylen, bb.zlen),
        "bbox_min": (bb.xmin, bb.ymin, bb.zmin),
        "volume": shape.Volume(),
        "area": shape.Area(),
        "solids": len(shape.Solids()),
        "genus": genus,
        "faces": len(faces),
        "face_types": face_types,
        "watertight": bool(mesh.is_watertight),
    }


def _rel_score(ours, target, zero_at=0.20):
    if target == 0:
        return 1.0 if ours == 0 else 0.0
    err = abs(ours - target) / abs(target)
    return max(0.0, 1.0 - err / zero_at)


def facts_score(measured, spec):
    """Proxy for the official score, using only the facts (no target shape)."""
    if measured["solids"] != 1:
        return {"total": 0.0, "reason": "not exactly one solid"}
    dims = float(np.mean([_rel_score(o, t) for o, t in zip(measured["bbox"], spec["bbox"])]))
    vol = _rel_score(measured["volume"], spec["volume"], zero_at=0.5)
    area = _rel_score(measured["area"], spec["area"], zero_at=0.5)
    if measured["genus"] is None:
        holes = 0.0
    else:
        g, t = measured["genus"], spec["genus"]
        holes = 1.0 if g == t else max(0.0, 1.0 - abs(g - t) / max(t, 1))
    total = 0.30 * vol + 0.30 * area + 0.20 * dims + 0.20 * holes
    return {"total": total, "volume": vol, "surface_area": area, "dimensions": dims, "holes": holes}


def _cylinder(diameter, length, centre, axis):
    d = np.array(axis, dtype=float)
    base = np.array(centre, dtype=float) - d * length / 2.0
    return cq.Solid.makeCylinder(diameter / 2.0, length, cq.Vector(*base), cq.Vector(*d))


def _unambiguous(group):
    """Safe to place automatically: one length for all, and every centre listed."""
    return len(set(group["lengths"])) <= 1 and group["missing_centres"] == 0 and group["length"]


def add_bosses(shape, spec, overlap=0.01):
    """Fuse the listed shafts/bosses. A tiny overlap closes rounding gaps in the facts.
    Returns (shape, skipped_groups) - skipped groups go to the LLM coder."""
    skipped = []
    for b in spec["bosses"]:
        if not _unambiguous(b):
            skipped.append(b)
            continue
        for c in b["centres"]:
            cyl = _cylinder(b["diameter"], b["length"] + overlap, c, b["axis"])
            shape = cyl if shape is None else shape.fuse(cyl)
    return shape, skipped


def cut_holes(shape, spec, extra=0.5):
    """Cut the listed holes/bores. Returns (shape, skipped_groups)."""
    skipped = []
    for h in spec["holes"]:
        if not _unambiguous(h):
            skipped.append(h)
            continue
        for c in h["centres"]:
            shape = shape.cut(_cylinder(h["diameter"], h["length"] + extra, c, h["axis"]))
    return shape, skipped


def build_from_facts(spec, base=None):
    """base: optional cq.Shape already in the facts frame (bbox min at the origin).
    Returns (shape, skipped_groups)."""
    shape, skipped_b = add_bosses(base, spec)
    if shape is None:
        raise ValueError("No base body and no placeable bosses: give a base (e.g. from the lazy coder).")
    shape, skipped_h = cut_holes(shape, spec)
    return shape.clean(), skipped_b + skipped_h


if __name__ == "__main__":
    import sys
    spec = parse_facts(sys.argv[1])
    print("\n".join(checklist(spec)))
    part, skipped = build_from_facts(spec)
    print("skipped groups for the LLM:", len(skipped))
    m = measure_part(part)
    print({k: m[k] for k in ("bbox", "volume", "area", "genus", "faces")})
    print(facts_score(m, spec))
    cq.exporters.export(part, "facts_part.step")
