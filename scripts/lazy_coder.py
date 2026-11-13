"""Lazy coder: a valid CAD solid in seconds, no AI.

Top, front and right silhouettes are scaled to the facts bounding box, extruded through the part
and intersected (a CAD visual hull). Clearly listed holes from facts.json are then cut.
Falls back to the bounding box if anything fails, so every case always gets a solid.

    python lazy_coder.py <inputs_dir> <outputs_dir>
"""
import sys
import time
from pathlib import Path

import cadquery as cq
import cv2
import numpy as np

from eval_tool import image_mask, case_views
from facts_tools import parse_facts, cut_holes, build_from_facts

# view -> (image u axis, image v axis, extrusion axis), axes as indices 0=X 1=Y 2=Z
PRISMS = {
    "top":   (0, 1, 2),
    "front": (0, 2, 1),
    "right": (1, 2, 0),
}


def _contours(mask, eps_px=1.5):
    m = mask.astype(np.uint8) * 255
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    shapes = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1:
            continue
        outer = cv2.approxPolyDP(c, eps_px, True).reshape(-1, 2)
        holes = []
        j = hier[i][2]
        while j != -1:
            h = cv2.approxPolyDP(cs[j], eps_px, True).reshape(-1, 2)
            if len(h) >= 3 and cv2.contourArea(cs[j]) > 4:
                holes.append(h)
            j = hier[j][0]
        if len(outer) >= 3 and cv2.contourArea(c) > 4:
            shapes.append((outer, holes))
    return shapes


def _to_3d(pts, shape_hw, bbox, u, v):
    h, w = shape_hw
    out = []
    for x, y in pts:
        p = [0.0, 0.0, 0.0]
        p[u] = (x + 0.5) / w * bbox[u]
        p[v] = (h - (y + 0.5)) / h * bbox[v]
        out.append(cq.Vector(*p))
    return out


def _prism(mask, bbox, u, v, ax, eps_px=1.5):
    solids = []
    for outer, holes in _contours(mask, eps_px):
        ow = cq.Wire.makePolygon(_to_3d(outer, mask.shape, bbox, u, v), close=True)
        iws = [cq.Wire.makePolygon(_to_3d(h, mask.shape, bbox, u, v), close=True) for h in holes]
        face = cq.Face.makeFromWires(ow, iws)
        d = [0.0, 0.0, 0.0]
        d[ax] = bbox[ax]
        solids.append(cq.Solid.extrudeLinear(face, cq.Vector(*d)))
    if not solids:
        return None
    s = solids[0]
    for o in solids[1:]:
        s = s.fuse(o)
    return s


def _largest_solid(shape):
    sols = shape.Solids()
    if not sols:
        return None
    return max(sols, key=lambda s: s.Volume())


def bbox_solid(bbox):
    return cq.Solid.makeBox(*bbox)


def _usable(shape):
    """Fix the shape and return it if it is one valid solid with volume, else None."""
    if shape is None:
        return None
    try:
        shape = shape.clean().fix()
        sol = _largest_solid(shape)
        if sol is None or sol.Volume() <= 0:
            return None
        sol = sol.fix()
        return sol if sol.isValid() else None
    except Exception:
        return None


def visual_hull(case_dir, spec, eps_px=1.5):
    views = case_views(str(case_dir))
    hull = None
    for name, (u, v, ax) in PRISMS.items():
        if name not in views:
            continue
        prism = _prism(image_mask(views[name]), spec["bbox"], u, v, ax, eps_px)
        if prism is None:
            continue
        hull = prism if hull is None else hull.intersect(prism)
    return hull



# ---------- isometric carving ----------
ISO_NAMES = ("iso1", "iso2")


def _iso_basis(name):
    from eval_tool import FIXED_VIEWS
    u = np.array(FIXED_VIEWS[name]["u"], float); u /= np.linalg.norm(u)
    v = np.array(FIXED_VIEWS[name]["v"], float); v /= np.linalg.norm(v)
    return u, v, np.cross(u, v)  # third axis points toward the viewer


def _iso_prism(hull, img, name, eps_px=1.5, margin=5.0):
    """Prism of one iso silhouette along its view direction, registered on `hull`.
    The iso image's horizontal axis (x+y, or -x-y) depends only on x and y, so its extent is fixed
    by the top silhouette, which the hull reproduces exactly: the image width gives the scale.
    Only the vertical offset is searched: the silhouette must fit inside the hull's projection."""
    from eval_tool import FIXED_VIEWS, project_mask, mesh_of
    u, v, w = _iso_basis(name)
    mesh = mesh_of(hull)
    pu, pv = mesh.vertices @ u, mesh.vertices @ v
    umin, umax, vmax = pu.min(), pu.max(), pv.max()
    s = (img.shape[1] - 1) / (umax - umin)
    hm = project_mask(mesh, FIXED_VIEWS[name], px_per_mm=s)
    if hm is None:
        return None
    H, W = hm.shape
    h, wd = img.shape[0], min(img.shape[1], W - 1)
    best = (-1.0, 0)
    for dv in range(0, max(1, H - h + 1)):
        sub = hm[dv:dv + h, 1:1 + wd]
        if sub.shape[0] < h:
            break
        inside = (img[:, :wd] & sub).sum() / max(img[:, :wd].sum(), 1)
        if inside > best[0]:
            best = (inside, dv)
    contain, dv = best
    if contain < 0.97:  # silhouette does not fit inside the hull: registration not trusted
        return None
    t = mesh.vertices @ w
    t0, length = t.min() - margin, (t.max() - t.min()) + 2 * margin

    def to3d(pts):
        return [cq.Vector(*((x / s + umin) * u + (vmax - (y + dv) / s) * v + t0 * w)) for x, y in pts]

    solids = []
    for outer, holes in _contours(img, eps_px):
        try:
            face = cq.Face.makeFromWires(cq.Wire.makePolygon(to3d(outer), close=True),
                                         [cq.Wire.makePolygon(to3d(hh), close=True) for hh in holes])
            solids.append(cq.Solid.extrudeLinear(face, cq.Vector(*(w * length))))
        except Exception:
            continue
    if not solids:
        return None
    p = solids[0]
    for o in solids[1:]:
        p = p.fuse(o)
    return p


def iso_carve(hull, case_dir, eps_px=1.5):
    """Intersect the visual hull with the prisms of the two isometric silhouettes."""
    views = case_views(str(case_dir))
    out = hull
    for name in ISO_NAMES:
        if name not in views:
            continue
        try:
            prism = _iso_prism(out, image_mask(views[name]), name, eps_px)
            if prism is not None:
                carved = _usable(out.intersect(prism))
                if carved is not None:
                    out = carved
        except Exception:
            continue
    return out


def _survives_step(shape):
    """True if the shape is still one valid solid after a STEP export and re-import, which is
    how every scorer reads it. Pixel-traced faces can pass in memory and fail after the round trip
    (OCP 7.9: test_case_7's hull scored 0 this way)."""
    import tempfile
    try:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rt.stp"
            export_step(shape, p)
            back = cq.importers.importStep(str(p)).val()
            return len(back.Solids()) == 1 and back.isValid()
    except Exception:
        return False


def _hull_candidates(case_dir, spec, eps_px):
    """[(label, shape)] built from the silhouettes at one polygon tolerance."""
    out = []
    hull = _usable(visual_hull(case_dir, spec, eps_px))
    if hull is None:
        return out
    bases = []
    try:
        iso = _usable(iso_carve(hull, case_dir, eps_px))
        if iso is not None and iso.Volume() < hull.Volume() * 0.999:
            bases.append(("hull iso", iso))
    except Exception:
        pass
    bases.append(("hull", hull))
    for label, base in bases:
        try:
            holed = _usable(cut_holes(base, spec)[0])
            if holed is not None:
                out.append((f"{label} + facts holes", holed))
        except Exception:
            pass
        out.append((label, base))
    return out


def candidates(case_dir):
    """All cheap candidates for one case: [(label, shape)], every shape a valid single solid."""
    case_dir = Path(case_dir)
    spec = parse_facts(case_dir / "facts.json")
    out = []
    # Coarser polygons only if the fine ones break on export; stop once a holed candidate survives.
    # Holed candidates first: the LLM hull chain seeds from the first label starting with "hull".
    holed, plain = [], []
    for eps in (1.5, 4.0, 6.0):
        try:
            found = [(lab, shp) for lab, shp in _hull_candidates(case_dir, spec, eps) if _survives_step(shp)]
        except Exception:
            found = []
        found = [(lab if eps == 1.5 else f"{lab} (eps {eps:g})", shp) for lab, shp in found]
        holed += [c for c in found if "facts holes" in c[0]]
        plain += [c for c in found if "facts holes" not in c[0]]
        if any("facts holes" in lab for lab, _ in found):
            break
    out += holed + plain
    if spec["bosses"]:
        try:
            built = _usable(build_from_facts(spec)[0])
            if built is not None:
                out.append(("facts build", built))
        except Exception:
            pass
    out.append(("bbox", bbox_solid(spec["bbox"])))
    return out


def lazy_part(case_dir, tmp_dir=None):
    """Pick the candidate with the best harshest proxy score."""
    import tempfile
    from eval_tool import evaluate_case
    from run_checks import harshest_score
    tmp_dir = Path(tmp_dir or tempfile.gettempdir())
    tmp_dir.mkdir(parents=True, exist_ok=True)
    best = (-1.0, None, None)
    for label, shape in candidates(case_dir):
        tmp = tmp_dir / f"lazy_{Path(case_dir).name}_{label.replace(' ', '_').replace('+', '')}.stp"
        try:
            export_step(shape, tmp)
            score, _ = harshest_score(evaluate_case(str(tmp), str(case_dir)))
        except Exception as e:
            print(f"   candidate '{label}' could not be scored: {e.__class__.__name__}: {e}")
            score = 0.0
        if score > best[0]:
            best = (score, shape, label)
    return best[1], f"{best[2]} (harshest {best[0]:.3f})"


def export_step(shape, path):
    cq.exporters.export(cq.Workplane().add(shape), str(path), exportType="STEP")


def run(inputs_dir, outputs_dir):
    inputs_dir, outputs_dir = Path(inputs_dir), Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    cases = sorted((p for p in inputs_dir.glob("test_case_*") if (p / "facts.json").is_file()),
                   key=lambda p: int(p.name.removeprefix("test_case_")))
    for case in cases:
        t0 = time.time()
        out = outputs_dir / f"{case.name}.stp"
        try:
            part, how = lazy_part(case)
        except Exception as e:
            part, how = bbox_solid(parse_facts(case / "facts.json")["bbox"]), f"bbox ({e.__class__.__name__})"
        export_step(part, out)
        print(f"{case.name}: {how}, volume {part.Volume():.0f} mm3, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python lazy_coder.py <inputs_dir> <outputs_dir>")
    run(sys.argv[1], sys.argv[2])
