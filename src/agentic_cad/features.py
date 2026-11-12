"""The feature sheet: facts.json and the axis silhouettes, read by code, so no number passes through the model.

read(case) -> {"exact":    facts.json unchanged, plus what follows from it by arithmetic (spans, coaxial stacks),
               "measured": outlines and see-through openings taken from the views, good to about 2 px}
The validator keeps checking against the raw facts.json, never against this sheet.
"""
import copy

import cv2
import numpy as np

from . import render
from .io import Case
from .validator import _axis

GROUPS = {"cylindrical_holes_and_bores": ("H", "hole"), "cylindrical_shafts_and_bosses": ("B", "boss")}
ALONG = {"Y": ("view_0_front", "view_1_back"), "X": ("view_3_right", "view_2_left"), "Z": ("view_4_top", "view_5_bottom")}
SNAP = 0.02  # mm; facts.json is rounded to 2 decimals


def _place(centre: list, axis: str, d: np.ndarray, lengths: list, box: dict) -> dict:
    """One cylinder: where it starts and ends, and which bounding-box faces it reaches."""
    place = {"centre": centre}
    if len(lengths) != 1:  # mixed lengths: facts.json does not say which cylinder has which
        return place
    length = lengths[0]
    if axis in ("X", "Y", "Z"):
        size = box[axis.lower()]
        a = centre["XYZ".index(axis)] - length / 2
        a = 0.0 if abs(a) <= SNAP else a
        b = size if abs(a + length - size) <= SNAP else a + length
        place[axis] = [round(a, 2), round(b, 2)]
        place["reaches"] = [f"{axis}=0"] * (a == 0) + [f"{axis}={size}"] * (b == size)
    else:
        c = np.array(centre, float)
        place["ends"] = [(c + s * length / 2 * d).round(2).tolist() for s in (-1, 1)]
    return place


def _exact(facts: dict) -> dict:
    exact = {k: copy.deepcopy(v) for k, v in facts.items() if not k.startswith("_")}
    lines = []  # [direction, point of the axis line nearest the origin, axis text, [(position along it, member)]]
    for key, (letter, kind) in GROUPS.items():
        for n, group in enumerate(exact.get(key, []), 1):
            group["id"] = f"{letter}{n}"
            axis, d = group["axis"], _axis(group["axis"])
            d = -d if d[np.argmax(np.abs(d))] < 0 else d
            group["at"] = [_place(c, axis, d, group.get("lengths", []), facts["bounding_box_mm"])
                           for c in group.pop("centres", [])]
            for place in group["at"]:
                c = np.array(place["centre"], float)
                foot = c - (c @ d) * d
                line = next((ln for ln in lines if abs(ln[0] @ d) > 0.999 and np.linalg.norm(ln[1] - foot) <= 0.1), None)
                if line is None:
                    lines.append(line := [d, foot, axis, []])
                member = {"id": group["id"], "kind": kind, "diameter": group["diameter"]}
                if axis in place:
                    member[axis] = place[axis]
                line[3].append((float(c @ d), member))
    exact["coaxial"] = [
        {"axis": axis,
         "line": ({k: round(float(v), 2) for k, v in zip("xyz", foot) if k.upper() != axis} if axis in ("X", "Y", "Z")
                  else {"point": foot.round(2).tolist()}),
         "members": [m for _, m in sorted(members, key=lambda pm: pm[0])]}
        for _, foot, axis, members in lines if len(members) > 1]
    return exact


def _shape(pts: np.ndarray, keys: tuple, nd: int, slack: float, corners: np.ndarray | None = None):
    """A closed contour in mm as circle, rectangle or polygon; also its centre and its largest extent."""
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    r = np.linalg.norm(pts - centre, axis=1)
    if np.ptp(r) <= 0.06 * r.mean() + slack:
        desc = {"shape": "circle", "centre": dict(zip(keys, centre.round(nd).tolist())),
                "diameter": round(2 * float(r.mean()), nd)}
    else:
        fill = cv2.contourArea(pts.astype(np.float32)) / float(np.prod(hi - lo))
        desc = {"shape": "rectangle" if fill > 0.98 else "polygon",
                **{k: [round(float(a), nd), round(float(b), nd)] for k, a, b in zip(keys, lo, hi)}}
        if fill <= 0.98:
            desc["fill"] = round(fill, 2)  # share of its own bounding rectangle
            if corners is not None:
                desc["points"] = corners.round(nd).tolist()
    return desc, centre, float((hi - lo).max())


def _corners(contour: np.ndarray, most: int = 24) -> np.ndarray:
    eps = 2.0
    while len(poly := cv2.approxPolyDP(contour, eps, True)) > most:
        eps *= 1.5
    return poly


def _measured(case: Case, exact: dict) -> dict:
    box = np.array(case.bbox, float)
    out = {"views": {}}
    for letter, pair in ALONG.items():  # opposite views have the same silhouette: one per axis is enough
        view = next((v for v in pair if v in case.views), None)
        if view is None:
            continue
        mask = render.input_mask(case.views[view])
        contours, tree = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        right, up, _ = render.camera(view)
        scale = render.px_per_mm(view, box)
        i, j = (k for k in range(3) if "XYZ"[k] != letter)
        keys, nd, slack = ("xyz"[i], "xyz"[j]), (2 if scale > 2 else 1), 1.5 / scale

        def mm(contour):  # pixel centres -> the two in-plane part coordinates, snapped onto the bounding box
            px = contour.reshape(-1, 2) + 0.5
            p = (box / 2 + np.outer((px[:, 0] - render.SIZE / 2) / scale, right)
                 + np.outer((render.SIZE / 2 - px[:, 1]) / scale, up))[:, [i, j]]
            p = np.where(np.abs(p) <= slack, 0, p)
            return np.where(np.abs(p - box[[i, j]]) <= slack, box[[i, j]], p)

        outer = max((c for c, h in zip(contours, tree[0]) if h[3] < 0), key=cv2.contourArea)
        outline = _shape(mm(outer), keys, nd, slack, mm(_corners(outer)))[0]
        openings = []
        for contour, h in zip(contours, tree[0]):
            if h[3] < 0 or cv2.contourArea(contour) < 40:  # an outer contour, or a speck
                continue
            desc, centre, size = _shape(mm(contour), keys, nd, slack)
            desc["is"] = []  # the facts.json holes this opening belongs to
            for group in exact.get("cylindrical_holes_and_bores", []):
                for place in group["at"] if group["axis"] == letter else []:
                    off = np.hypot(place["centre"][i] - centre[0], place["centre"][j] - centre[1])
                    if off <= max(2 * slack, 0.05 * group["diameter"]) and size <= 1.05 * group["diameter"] + 2 * slack:
                        place["seen_through"] = view
                        if group["id"] not in desc["is"]:
                            desc["is"].append(group["id"])
            openings.append(desc)
        out["views"][view] = {"plane": (keys[0] + keys[1]).upper(), "pixel_mm": round(1 / scale, 3),
                              "outline": outline, "openings": openings}

        along = [g for key in GROUPS for g in exact.get(key, []) if g["axis"] == letter]
        central = all(not g.get("more_not_listed") and np.hypot(p["centre"][i] - box[i] / 2, p["centre"][j] - box[j] / 2) <= 0.1
                      for g in along for p in g["at"])
        if ("revolved_about" not in out and outline["shape"] == "circle" and central
                and all(abs(outline["diameter"] - box[k]) <= 0.01 * box[k] + 2 * slack for k in (i, j))):
            out["revolved_about"] = letter  # a hint: the outline along this axis is one full circle
    return out


def read(case: Case) -> dict:
    exact = _exact(case.facts)
    return {"exact": exact, "measured": _measured(case, exact)}
