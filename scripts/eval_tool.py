"""Strict proxy evaluator for Sphere Forge parts.

evaluate(step_path, facts_path, views=None, view_map=None) -> dict with every proxy in [0, 1].

Proxies (strict versions):
  V1 volume ratio, V2 inside-hull fraction, V3 axis silhouette IoU, V4 IoU estimate
  S1 area ratio, S2 contour match (0.5-10 % of size), S2_strict (0.5 %), S3 face-type match,
  S4 feature positions, S5 iso silhouette IoU (handedness)
  D1 bbox per axis, D2 bbox sorted, D3 feature dimensions
  H1 genus exact, H2 hole groups, H3 silhouette holes

views:    {"front": path, "back": ..., "left", "right", "top", "bottom", "iso1", "iso2"}
view_map: {view_name: spec} from calibrate_views() on a practice part with a known answer.
"""
import itertools
import math

import cadquery as cq
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage

from facts_tools import parse_facts

AXIS_VIEWS = ("front", "back", "left", "right", "top", "bottom")

# Camera conventions from the hackathon README (part's own X/Y/Z frame).
# u = direction pointing right in the image, v = direction pointing up in the image.
_S3 = 1 / np.sqrt(3)
FIXED_VIEWS = {
    "front":  {"u": (1, 0, 0),  "v": (0, 0, 1)},    # looking along +Y
    "back":   {"u": (-1, 0, 0), "v": (0, 0, 1)},    # looking along -Y
    "left":   {"u": (0, -1, 0), "v": (0, 0, 1)},    # looking along +X
    "right":  {"u": (0, 1, 0),  "v": (0, 0, 1)},    # looking along -X
    "top":    {"u": (1, 0, 0),  "v": (0, 1, 0)},    # looking along -Z
    "bottom": {"u": (1, 0, 0),  "v": (0, -1, 0)},   # looking along +Z
    "iso1":   {"u": (1, 1, 0),  "v": (-1, 1, 2)},   # from +X -Y +Z (assumed Z-up camera)
    "iso2":   {"u": (-1, -1, 0), "v": (-1, 1, 2)},  # from -X +Y -Z (assumed Z-up camera)
}
VIEW_FILES = {
    "front": "view_0_front.png", "back": "view_1_back.png", "left": "view_2_left.png",
    "right": "view_3_right.png", "top": "view_4_top.png", "bottom": "view_5_bottom.png",
    "iso1": "view_6_iso_front_right_top.png", "iso2": "view_7_iso_back_left_bottom.png",
}


def case_views(case_dir):
    """Image paths of one test case folder (artifacts/inputs/test_case_<n>)."""
    import os
    return {k: os.path.join(case_dir, "images", f) for k, f in VIEW_FILES.items()
            if os.path.exists(os.path.join(case_dir, "images", f))}
ISO_VIEWS = ("iso1", "iso2")
GRID = 256
THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.10)


# ---------- geometry ----------

def load_step(path):
    return cq.importers.importStep(path).val()


def to_facts_frame(shape):
    """Move the shape so its bounding-box minimum corner is at the origin, like the facts."""
    bb = shape.BoundingBox()
    return shape.translate(cq.Vector(-bb.xmin, -bb.ymin, -bb.zmin))


def mesh_of(shape, tol=0.2):
    """Triangle mesh of the shape; retries with finer tolerances until it is watertight."""
    m = None
    for t in (tol, tol / 4, tol / 16):
        verts, tris = shape.tessellate(t)
        m = trimesh.Trimesh(vertices=np.array([(v.x, v.y, v.z) for v in verts]),
                            faces=np.array(tris), process=True)
        m.merge_vertices()
        if m.is_watertight:
            return m
        # A single zero-area sliver triangle from the mesher can break watertightness of an
        # otherwise valid solid (seen on complex LLM parts): drop degenerate faces and re-merge.
        m.update_faces(m.nondegenerate_faces())
        m.remove_unreferenced_vertices()
        m.merge_vertices(digits_vertex=4)
        if m.is_watertight:
            return m
    return m


def rel(ours, target, zero_at=0.20):
    if target == 0:
        return 1.0 if ours == 0 else 0.0
    return max(0.0, 1.0 - abs(ours - target) / abs(target) / zero_at)


def cylinders_of(shape):
    """Every cylindrical face: diameter, unit axis, a point on the axis (facts frame)."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    out = []
    for f in shape.Faces():
        if f.geomType() != "CYLINDER":
            continue
        cyl = BRepAdaptor_Surface(f.wrapped).Cylinder()
        ax = cyl.Axis()
        d, p = ax.Direction(), ax.Location()
        out.append({"diameter": 2 * cyl.Radius(),
                    "axis": np.array([d.X(), d.Y(), d.Z()]),
                    "point": np.array([p.X(), p.Y(), p.Z()])})
    return out


def _on_axis(point, cyl, tol):
    v = np.asarray(point) - cyl["point"]
    return np.linalg.norm(v - np.dot(v, cyl["axis"]) * cyl["axis"]) <= tol


def match_groups(ours, groups, size):
    """Fraction of listed cylinders (holes or bosses) that we reproduce: diameter within 1 %,
    parallel axis, and the listed centre on our axis within 0.5 % of part size."""
    total, hit, dim_scores = 0, 0, []
    for g in groups:
        a = np.array(g["axis"])
        for c in g["centres"]:
            total += 1
            best = None
            for cy in ours:
                if abs(abs(np.dot(cy["axis"], a)) - 1) > 1e-3:
                    continue
                if not _on_axis(c, cy, 0.005 * size):
                    continue
                s = rel(cy["diameter"], g["diameter"])
                best = s if best is None else max(best, s)
            if best is not None:
                dim_scores.append(best)
                if best >= 0.95:
                    hit += 1
        total += g.get("missing_centres", 0)
    pos = hit / total if total else 1.0
    dims = float(np.mean(dim_scores)) if dim_scores else (1.0 if total == 0 else 0.0)
    return pos, dims


# ---------- views ----------

def _view_basis(spec):
    """spec = {"u": image-right vector, "v": image-up vector}
    or (direction tuple, up tuple, flip_u, flip_v) -> (u, v) unit vectors."""
    if isinstance(spec, dict):
        u = np.array(spec["u"], float); v = np.array(spec["v"], float)
        return u / np.linalg.norm(u), v / np.linalg.norm(v)
    d = np.array(spec[0], float); d /= np.linalg.norm(d)
    up = np.array(spec[1], float)
    u = np.cross(up, d)
    if np.linalg.norm(u) < 1e-6:
        return None
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    if spec[2]:
        u = -u
    if spec[3]:
        v = -v
    return u, v


def project_mask(mesh, spec, px_per_mm=None, size=GRID):
    basis = _view_basis(spec)
    if basis is None:
        return None
    u, v = basis
    pts = np.stack([mesh.vertices @ u, -(mesh.vertices @ v)], axis=1)
    pts -= pts.min(axis=0)
    ext = pts.max(axis=0)
    scale = px_per_mm if px_per_mm else (size - 2) / max(ext.max(), 1e-9)
    w, h = int(math.ceil(ext[0] * scale)) + 2, int(math.ceil(ext[1] * scale)) + 2
    img = Image.new("1", (max(w, 2), max(h, 2)), 0)
    draw = ImageDraw.Draw(img)
    pp = pts * scale + 1
    for tri in mesh.faces:
        draw.polygon([tuple(pp[i]) for i in tri], fill=1)
    return np.array(img, dtype=bool)


def image_mask(path, white=235, min_frac=0.005):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    m = (a < white).any(axis=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_frac * m.sum()]
    m = np.isin(lab, keep)
    return crop(m)


def crop(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return m
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _same_canvas(a, b):
    h, w = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])
    A = np.zeros((h, w), bool); B = np.zeros((h, w), bool)
    A[:a.shape[0], :a.shape[1]] = a
    B[:b.shape[0], :b.shape[1]] = b
    return A, B


def mask_iou(a, b):
    A, B = _same_canvas(a, b)
    u = (A | B).sum()
    return float((A & B).sum() / u) if u else 0.0


def contour_match(a, b, thresholds=THRESHOLDS):
    A, B = _same_canvas(a, b)
    ba = A & ~ndimage.binary_erosion(A)
    bb = B & ~ndimage.binary_erosion(B)
    if not ba.any() or not bb.any():
        return 0.0, 0.0
    da = ndimage.distance_transform_edt(~ba)
    db = ndimage.distance_transform_edt(~bb)
    size = math.hypot(*A.shape)
    scores = []
    for t in thresholds:
        r = t * size
        scores.append(0.5 * ((db[ba] <= r).mean() + (da[bb] <= r).mean()))
    return float(np.mean(scores)), float(scores[0])


def inner_holes(m):
    filled = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(filled & ~m)
    return n


def _axis_px_per_mm(spec, img_mask, bbox):
    u, v = _view_basis(spec)
    ext_u = np.abs(np.array(u)) @ np.array(bbox)
    return img_mask.shape[1] / ext_u if ext_u > 0 else None


# ---------- view calibration (run once on a practice part with its answer) ----------

def candidate_specs(iso=False):
    if not iso:
        dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    else:
        dirs = list(itertools.product((1, -1), repeat=3))
    ups = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    for d, up, fu, fv in itertools.product(dirs, ups, (False, True), (False, True)):
        if _view_basis((d, up, fu, fv)) is not None:
            yield (d, up, fu, fv)


def calibrate_views(answer_step, views):
    """Find, for each view image, the projection that matches the known answer best."""
    mesh = mesh_of(to_facts_frame(load_step(answer_step)))
    view_map = {}
    for name, path in views.items():
        target = image_mask(path)
        best = (-1, None)
        for spec in candidate_specs(iso=name in ISO_VIEWS):
            ours = crop(project_mask(mesh, spec, size=max(target.shape)))
            ours = np.array(Image.fromarray(ours).resize((target.shape[1], target.shape[0])))
            s = mask_iou(ours, target)
            if s > best[0]:
                best = (s, spec)
        view_map[name] = best[1]
        print(f"{name}: IoU {best[0]:.3f} with {best[1]}")
    return view_map


# ---------- main evaluation ----------

def evaluate_case(step_path, case_dir):
    """Evaluate a STEP against one test case folder, with the README camera conventions."""
    import os
    return evaluate(step_path, os.path.join(case_dir, "facts.json"),
                    views=case_views(case_dir), view_map=FIXED_VIEWS)


def evaluate(step_path, facts_path, views=None, view_map=None):
    spec = parse_facts(facts_path)
    shape = to_facts_frame(load_step(step_path))
    mesh = mesh_of(shape)
    size = float(np.linalg.norm(spec["bbox"]))
    r = {}

    solids = len(shape.Solids())
    r["valid"] = 1.0 if (solids == 1 and mesh.is_watertight and shape.isValid()) else 0.0

    bb = shape.BoundingBox()
    ours_bb = (bb.xlen, bb.ylen, bb.zlen)
    vol, area = shape.Volume(), shape.Area()

    # Dimensions
    r["D1_bbox_axis"] = float(np.mean([rel(o, t) for o, t in zip(ours_bb, spec["bbox"])]))
    r["D2_bbox_sorted"] = float(np.mean([rel(o, t) for o, t in zip(sorted(ours_bb), sorted(spec["bbox"]))]))
    cyls = cylinders_of(shape)
    pos_h, dim_h = match_groups(cyls, spec["holes"], size)
    pos_b, dim_b = match_groups(cyls, spec["bosses"], size)
    r["D3_feature_dims"] = float(np.mean([dim_h, dim_b]))

    # Volume
    r["V1_volume_ratio"] = rel(vol, spec["volume"])
    # Surface
    r["S1_area_ratio"] = rel(area, spec["area"])
    ft_t, ft_o = spec["face_types"], {}
    for f in shape.Faces():
        ft_o[f.geomType().upper()] = ft_o.get(f.geomType().upper(), 0) + 1
    keys = set(ft_t) | set(ft_o)
    diff = sum(abs(ft_t.get(k, 0) - ft_o.get(k, 0)) for k in keys)
    r["S3_face_types"] = max(0.0, 1.0 - diff / max(sum(ft_t.values()), 1))
    r["S4_feature_positions"] = float(np.mean([pos_h, pos_b]))

    # Holes
    genus = int(round((2 - mesh.euler_number) / 2)) if mesh.is_watertight else None
    r["genus"] = genus
    r["H1_genus_exact"] = 1.0 if genus == spec["genus"] else 0.0
    r["H2_hole_groups"] = pos_h

    # View-based proxies
    if views and view_map:
        ious, s2, s2s, hole_hits, hull_inside = [], [], [], [], []
        for name in AXIS_VIEWS:
            if name not in views or name not in view_map:
                continue
            target = image_mask(views[name])
            ppm = _axis_px_per_mm(view_map[name], target, spec["bbox"])
            ours = crop(project_mask(mesh, view_map[name], px_per_mm=ppm))
            ious.append(mask_iou(ours, target))
            m, s = contour_match(ours, target)
            s2.append(m); s2s.append(s)
            hole_hits.append(1.0 if inner_holes(ours) == inner_holes(target) else 0.0)
            A, B = _same_canvas(ours, target)
            hull_inside.append((A & B).sum() / max(A.sum(), 1))
        if ious:
            r["V3_silhouette_iou"] = float(np.mean(ious))
            r["S2_contour"] = float(np.mean(s2))
            r["S2_contour_strict"] = float(np.mean(s2s))
            r["H3_silhouette_holes"] = float(np.mean(hole_hits))
            inside = float(np.min(hull_inside))
            r["V2_inside_hull"] = inside
            overlap = min(vol * inside, spec["volume"])
            r["V4_iou_estimate"] = overlap / (vol + spec["volume"] - overlap)
        iso = []
        for name in ISO_VIEWS:
            if name in views and name in view_map:
                target = image_mask(views[name])
                ours = crop(project_mask(mesh, view_map[name], size=max(target.shape)))
                ours = np.array(Image.fromarray(ours).resize((target.shape[1], target.shape[0])))
                iso.append(mask_iou(ours, target))
        if iso:
            r["S5_iso_iou"] = float(np.mean(iso))

    # Strict combined proxy in the official weighting (best guess before calibration)
    vol_p = r.get("V4_iou_estimate", r["V1_volume_ratio"])
    surf_p = r.get("S2_contour", r["S1_area_ratio"])
    r["combined_strict"] = r["valid"] * (0.30 * vol_p + 0.30 * surf_p
                                         + 0.20 * min(r["D1_bbox_axis"], r["D3_feature_dims"])
                                         + 0.20 * r["H1_genus_exact"])
    return r
