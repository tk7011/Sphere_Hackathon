"""Stage 3: measure the exported solid with CadQuery/OCP and compare it with facts.json."""
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.TopAbs import TopAbs_REVERSED

BBOX_TOL, VOLUME_TOL, DIAMETER_TOL = 0.01, 0.03, 0.02
AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


@dataclass
class Report:
    solid_ok: bool = False  # exactly one valid closed solid: may be saved as a candidate
    ok: bool = False  # and it matches facts.json within tolerance
    feedback: str = ""
    shape: cq.Shape | None = None
    bbox: tuple = ()
    volume: float = 0.0
    genus: int = 0


def genus(shape: cq.Shape) -> int:
    """Through-hole count from the B-rep topology (Euler-Poincare: V - E + F - (L - F) = 2(S - G))."""
    v, f, loops, s = (len(x) for x in (shape.Vertices(), shape.Faces(), shape.Wires(), shape.Shells()))
    e = sum(not BRep_Tool.Degenerated_s(edge.wrapped) for edge in shape.Edges())
    return s - (v - e + 2 * f - loops) // 2


def hole_cylinders(shape: cq.Shape) -> list[tuple[float, np.ndarray]]:
    """(diameter, axis direction) of every concave full cylinder; a hole split into several faces counts once."""
    spans: dict[tuple, float] = {}
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cyl = BRepAdaptor_Surface(face.wrapped).Cylinder()
        if cyl.Direct() != (face.wrapped.Orientation() == TopAbs_REVERSED):
            continue  # normal points away from the axis: a shaft or boss, not a hole
        axis = cyl.Axis()
        d = np.array([axis.Direction().X(), axis.Direction().Y(), axis.Direction().Z()])
        p = np.array([axis.Location().X(), axis.Location().Y(), axis.Location().Z()])
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        p = p - (p @ d) * d  # the point of the axis closest to the origin identifies the axis line
        key = (round(2 * cyl.Radius(), 2), *np.round(d, 3).tolist(), *np.round(p, 1).tolist())
        u0, u1, _, _ = face._uvBounds()
        spans[key] = spans.get(key, 0.0) + (u1 - u0)
    return [(k[0], np.array(k[1:4])) for k, span in spans.items() if span > 6.1]  # ~350 deg: holes, not arcs


def _axis(text: str) -> np.ndarray:
    v = np.array(AXES.get(text) or [float(t) for t in text.strip("() ").split(",")], float)
    return v / np.linalg.norm(v)


def load_solid(step_path: Path):
    """(solid, "") if the file holds exactly one valid closed solid, else (None, why not)."""
    try:
        solids = [s for shape in cq.importers.importStep(str(step_path)).vals() for s in shape.Solids()]
    except Exception as exc:  # an unreadable STEP is a normal outcome of a bad script
        return None, f"the STEP file could not be read: {exc}"
    if len(solids) != 1:
        return None, f"the result has {len(solids)} solids, it must be exactly 1: union all bodies into one solid"
    shape = solids[0]
    if not shape.isValid() or shape.Volume() <= 0 or not all(shell.Closed() for shell in shape.Shells()):
        return None, "the result is not a valid closed solid"
    return shape, ""


def validate(step_path: Path, facts: dict) -> Report:
    rep = Report()
    shape, rep.feedback = load_solid(step_path)
    if shape is None:
        return rep
    box = shape.BoundingBox()
    rep.shape, rep.bbox, rep.volume, rep.genus = shape, (box.xlen, box.ylen, box.zlen), shape.Volume(), genus(shape)
    rep.solid_ok = True

    problems: list[str] = []

    def off(name, got, want, tol, unit):
        if abs(got - want) > tol * want:
            problems.append(f"{name} is {got:.2f} {unit}, must be {want:.2f} {unit} ({(got - want) / want:+.1%})")

    for a, got in zip("xyz", rep.bbox):
        off(f"bounding box {a.upper()}", got, facts["bounding_box_mm"][a], BBOX_TOL, "mm")
    off("volume", rep.volume, facts["volume_mm3"], VOLUME_TOL, "mm3")
    if rep.genus != facts["through_holes_genus"]:
        problems.append(f"the solid has {rep.genus} through-holes (genus), must be {facts['through_holes_genus']}")
    holes = hole_cylinders(shape)
    for group in facts.get("cylindrical_holes_and_bores", []):
        want_d, want_axis = group["diameter"], _axis(group["axis"])
        found = sum(abs(d - want_d) <= DIAMETER_TOL * want_d and abs(direction @ want_axis) > 0.99
                    for d, direction in holes)
        if found < group["count"]:
            problems.append(f"holes of diameter {want_d} along {group['axis']}: found {found}, must be {group['count']}")
    rep.ok, rep.feedback = not problems, "; ".join(problems)
    return rep
