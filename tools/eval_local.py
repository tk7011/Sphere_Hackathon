"""Score the .stp files of an output dir against the inputs with our own proxies (not the hidden scorer).

    python tools/eval_local.py [--input_dir artifacts/inputs] [--output_dir artifacts/outputs]
"""
import argparse
import time
from pathlib import Path

from agentic_cad.io import load_cases
from agentic_cad.pipeline import evaluate, input_masks, print_table

REPO_ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=REPO_ROOT / "artifacts/inputs")
    parser.add_argument("--output_dir", type=Path, default=REPO_ROOT / "artifacts/outputs")
    args = parser.parse_args()

    rows = []
    for case in load_cases(args.input_dir):
        start = time.monotonic()
        rep, scores, _, _ = evaluate(args.output_dir / f"{case.name}.stp", case, input_masks(case))
        rows.append({"part": case.name, "best": "ok" if rep.ok else "off" if scores else "INVALID",
                     **(scores or {}), "seconds": time.monotonic() - start})
        if rep.feedback:
            print(f"{case.name}: {rep.feedback}")
    print_table(rows)
