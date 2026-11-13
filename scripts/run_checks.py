"""Score STEP files against the hackathon test cases with the strict proxies.

Usage (from the folder with facts_tools.py and eval_tool.py):
    python run_checks.py <repo>/artifacts/inputs <folder with test_case_<n>.stp>

Prints every proxy, the harshest score per family and the combined score for each test case,
and writes scores.csv. No answers needed: everything is compared with facts.json and the 8 views.
"""
import csv
import sys
from pathlib import Path

from eval_tool import evaluate_case

FAMILIES = {
    "volume":     (0.30, ["V1_volume_ratio", "V2_inside_hull", "V3_silhouette_iou", "V4_iou_estimate"]),
    "surface":    (0.30, ["S1_area_ratio", "S2_contour", "S2_contour_strict",
                          "S4_feature_positions", "S5_iso_iou"]),
    "dimensions": (0.20, ["D1_bbox_axis", "D2_bbox_sorted", "D3_feature_dims"]),
    "holes":      (0.20, ["H1_genus_exact", "H2_hole_groups", "H3_silhouette_holes"]),
}
# S3_face_types is left out: it scored 0.67 on a correct part (CAD kernels split faces differently).


def harshest_score(r, exclude=()):
    if r.get("valid", 0.0) == 0.0:
        return 0.0, {}
    total, picked = 0.0, {}
    for fam, (w, names) in FAMILIES.items():
        vals = [(n, r[n]) for n in names if n not in exclude and isinstance(r.get(n), float)]
        if not vals:
            continue
        name, val = min(vals, key=lambda x: x[1])
        picked[fam] = (name, round(val, 3))
        total += w * val
    return total, picked


def main(inputs_dir, outputs_dir):
    inputs_dir, outputs_dir = Path(inputs_dir), Path(outputs_dir)
    cases = sorted((p for p in inputs_dir.glob("test_case_*") if (p / "facts.json").is_file()),
                   key=lambda p: int(p.name.removeprefix("test_case_")))
    rows = []
    for case in cases:
        step = outputs_dir / f"{case.name}.stp"
        if not step.is_file():
            print(f"{case.name}: no output file -> 0")
            rows.append({"case": case.name, "harshest": 0.0, "combined": 0.0})
            continue
        try:
            r = evaluate_case(str(step), str(case))
        except Exception as e:
            print(f"{case.name}: FAILED to evaluate ({e}) -> 0")
            rows.append({"case": case.name, "harshest": 0.0, "combined": 0.0})
            continue
        harsh, picked = harshest_score(r)
        print(f"{case.name}: harshest {harsh:.3f} | combined {r['combined_strict']:.3f} | {picked}")
        rows.append({"case": case.name, "harshest": round(harsh, 4),
                     "combined": round(r["combined_strict"], 4),
                     **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
    if rows:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "harshest", "combined"), k))
        with open("scores.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        mean = sum(r["harshest"] for r in rows) / len(rows)
        print(f"\nMean harshest score over {len(rows)} cases: {mean:.3f}  (saved scores.csv)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python run_checks.py <inputs_dir> <outputs_dir>")
    main(sys.argv[1], sys.argv[2])
