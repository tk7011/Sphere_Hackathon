import argparse
from pathlib import Path

from agentic_cad.pipeline import run_all
from lazy_coder import export_step, lazy_part

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = REPO_ROOT / "artifacts/inputs"
DEFAULT_OUTPUTS = REPO_ROOT / "artifacts/outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUTS)
    return parser.parse_args()


def lazy_candidate(case_dir: Path, step_path: Path) -> None:
    """The V0 lazy coder (visual hull + holes from facts, no AI) as one more candidate per part."""
    part, how = lazy_part(case_dir)
    print(f"  [{case_dir.name}] lazy coder: {how}")
    export_step(part, step_path)


if __name__ == "__main__":
    args = parse_args()
    run_all(args.input_dir, args.output_dir, extra_candidates={"lazy": lazy_candidate})
