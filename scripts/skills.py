"""CAD skills: helper functions preloaded into every LLM-generated CadQuery script.

cad_runner.py sets `_SPEC` (the parsed facts.json of the current case) and injects every name in
`__all__` into the script's namespace. SKILLS_DOC is appended to the system prompt.

All functions accept a cq.Workplane or cq.Shape and return a cq.Workplane holding ONE solid.
Every boolean / fillet is validated: an operation that breaks the solid is skipped, never fatal.
"""
import math

import cadquery as cq
import numpy as np

__all__ = ["cyl", "safe_union", "safe_cut", "safe_fillet", "safe_chamfer", "polar_array",
           "revolve_profile", "facts_holes", "facts_bosses"]

_SPEC = None  # parsed facts.json (facts_tools.parse_facts), set by cad_runner before exec
SKIPPED = []  # human-readable notes about operations that were skipped (reported in feedback)


def _shape(x):
    if isinstance(x, cq.Workplane):
        vals = [v for v in x.vals() if isinstance(v, cq.Shape)]
        if not vals:
            raise ValueError("empty Workplane")
        x = vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    if not isinstance(x, cq.Shape):
        raise TypeError(f"expected a cq.Workplane or cq.Shape, got {type(x).__name__}")
    return x


def _wp(s):
    return cq.Workplane("XY").add(s)


def _valid_single(s):
    try:
        sols = s.Solids()
        return len(sols) == 1 and s.isValid() and sols[0].Volume() > 1e-9
    except Exception:  # noqa: BLE001
        return False


def _one_solid(s):
    sols = s.Solids()
    return sols[0] if len(sols) == 1 else s


def cyl(d, p0, p1):
    """Solid cylinder of diameter d from point p0 to point p1 (any direction)."""
    a, b = cq.Vector(*p0), cq.Vector(*p1)
    v = b - a
    if v.Length <= 0:
        raise ValueError("cyl: p0 and p1 coincide")
    return _wp(cq.Solid.makeCylinder(d / 2.0, v.Length, a, v.normalized()))


def _boolean(body, others, op, label):
    s = _shape(body)
    for o in others:
        try:
            r = (s.fuse(_shape(o)) if op == "union" else s.cut(_shape(o))).clean()
            if _valid_single(r):
                s = _one_solid(r)
            else:
                SKIPPED.append(f"{label}: result invalid or not one solid, skipped")
        except Exception as e:  # noqa: BLE001
            SKIPPED.append(f"{label}: {type(e).__name__}, skipped")
    return _wp(s)


def safe_union(body, *others):
    """Union each of `others` into body; any union that breaks validity is skipped."""
    return _boolean(body, others, "union", "safe_union")


def safe_cut(body, *others):
    """Cut each of `others` from body; any cut that breaks validity is skipped."""
    return _boolean(body, others, "cut", "safe_cut")


def _edge_op(body, r, selector, edges, op):
    wp = _wp(_shape(body))
    try:
        sel = wp.edges(selector) if selector else wp.newObject(list(edges or []))
        if not sel.vals():
            SKIPPED.append(f"safe_{op}({r}, {selector!r}): no edges selected")
            return wp
        res = sel.fillet(r) if op == "fillet" else sel.chamfer(r)
        s = _shape(res)
        if _valid_single(s):
            return _wp(_one_solid(s))
        SKIPPED.append(f"safe_{op}({r}, {selector!r}): made the solid invalid, skipped")
    except Exception as e:  # noqa: BLE001
        SKIPPED.append(f"safe_{op}({r}, {selector!r}): {type(e).__name__}, skipped")
    return wp


def safe_fillet(body, r, selector=None, edges=None):
    """Fillet edges chosen by a CadQuery selector string (e.g. "|Z", ">Z", "%CIRCLE") or an
    explicit list of cq.Edge; skipped (body returned unchanged) if it fails or breaks validity."""
    return _edge_op(body, r, selector, edges, "fillet")


def safe_chamfer(body, d, selector=None, edges=None):
    """Like safe_fillet, but a chamfer of length d."""
    return _edge_op(body, d, selector, edges, "chamfer")


def polar_array(feature, n, center=(0, 0, 0), axis=(0, 0, 1), start_deg=0.0, total_deg=360.0):
    """n copies of `feature` rotated about the axis through `center` (fins, bolt circles,
    spokes). Returns ONE fused solid; place the feature at its first position (start_deg=0).
    For a partial arc pass total_deg (copies are then spaced total_deg/(n-1))."""
    base = _shape(feature)
    c, a = cq.Vector(*center), cq.Vector(*center) + cq.Vector(*axis)
    step = total_deg / n if abs(total_deg - 360.0) < 1e-9 else total_deg / max(n - 1, 1)
    out = None
    for i in range(n):
        piece = base.rotate(c, a, start_deg + i * step)
        out = piece if out is None else out.fuse(piece)
    return _wp(_one_solid(out.clean()))


def revolve_profile(points, center=(0.0, 0.0), z0=0.0):
    """Turned/axisymmetric part: revolve a closed (r, z) polygon 360 deg about a vertical axis
    through (center_x, center_y). points: [(r, z), ...] with r >= 0 in mm, z absolute
    (plus z0). Arcs: approximate with enough points, or build the profile yourself."""
    wp = cq.Workplane("XZ").polyline([(r, z + z0) for r, z in points]).close()
    solid = wp.revolve(360, (0, 0, 0), (0, 1, 0))  # XZ local y = global Z
    return solid.translate((center[0], center[1], 0))


def _facts_groups(kind):
    if _SPEC is None:
        raise RuntimeError("facts not loaded")
    return _SPEC["holes" if kind == "holes" else "bosses"]


def _facts_op(body, kind, extra):
    s = _shape(body)
    bb = s.BoundingBox()
    off = np.array([bb.xmin, bb.ymin, bb.zmin])  # facts positions are from the bbox min corner
    done = 0
    for g in _facts_groups(kind):
        lengths = set(g["lengths"])
        if len(lengths) > 1 or g["missing_centres"] or not g["length"]:
            SKIPPED.append(f"facts_{kind}: d={g['diameter']} has several lengths or unlisted "
                           f"centres; model it yourself")
            continue
        d_ax = np.array(g["axis"], float)
        for c in g["centres"]:
            mid = np.array(c, float) + off
            L = g["length"] + extra
            p0, p1 = mid - d_ax * L / 2, mid + d_ax * L / 2
            tool = _shape(cyl(g["diameter"], p0, p1))
            try:
                r = (s.cut(tool) if kind == "holes" else s.fuse(tool)).clean()
                if _valid_single(r):
                    s = _one_solid(r)
                    done += 1
                else:
                    SKIPPED.append(f"facts_{kind}: d={g['diameter']} at {c} broke the solid, skipped")
            except Exception as e:  # noqa: BLE001
                SKIPPED.append(f"facts_{kind}: d={g['diameter']} at {c}: {type(e).__name__}, skipped")
    return _wp(s)


def _genus(s):
    try:
        from eval_tool import mesh_of
        m = mesh_of(s)
        return int(round((2 - m.euler_number) / 2)) if m.is_watertight else None
    except Exception:  # noqa: BLE001
        return None


def facts_holes(body, extra=0.0):
    """Cut EVERY hole/bore listed in facts.json exactly (diameter, axis, centre, length), relative
    to body's bbox min corner. Call it at the end on your main body (before fillets).
    Re-cutting a hole you already made is harmless. Guarded: if the cuts move the through-hole
    count (genus) AWAY from facts.json's value, the body is returned unchanged."""
    before = _shape(body)
    after = _facts_op(before, "holes", extra)
    target = (_SPEC or {}).get("genus")
    if target is not None:
        gb, ga = _genus(before), _genus(_shape(after))
        if gb is not None and ga is not None and abs(ga - target) > abs(gb - target):
            SKIPPED.append(f"facts_holes: would change through-holes {gb} -> {ga} (target {target}); "
                           "reverted. Cut the holes yourself and check which passages break through.")
            return _wp(before)
    return after


def facts_bosses(body, overlap=0.01):
    """Fuse every shaft/boss cylinder listed in facts.json exactly onto body."""
    return _facts_op(body, "bosses", overlap)


SKILLS_DOC = """
PRELOADED SKILLS (already defined in your script; do not import or redefine them). Each takes a
cq.Workplane or cq.Shape and returns a cq.Workplane with one solid; failing operations are skipped
safely and reported back to you, never fatal:
- cyl(d, p0, p1): cylinder of diameter d between two points (any axis, incl. skewed holes).
- safe_union(body, *parts) / safe_cut(body, *tools): booleans that skip any step that breaks the solid.
- safe_fillet(body, r, selector) / safe_chamfer(body, d, selector): e.g. safe_fillet(body, 2, "|Z").
- polar_array(feature, n, center, axis=(0,0,1), start_deg=0): n rotated copies fused (fins, bolt
  circles, spokes). Model ONE instance at its first angle, then pattern it.
- revolve_profile([(r, z), ...], center=(cx, cy)): turned parts (flanges, cones, domes) from an
  (r, z) outline revolved about a vertical axis through (cx, cy).
- facts_holes(body): cuts EVERY hole/bore listed in facts.json exactly (diameter, axis, centre,
  length). Holes are 20 % of the score and counted exactly: call it on your main body before
  fillets, e.g. `body = facts_holes(body)`. Groups it cannot place are reported; model those.
- facts_bosses(body): fuses every listed shaft/boss cylinder exactly.
"""
