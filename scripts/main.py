import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cadquery as cq

from facts_tools import parse_facts
from lazy_coder import export_step, lazy_part

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = REPO_ROOT / "artifacts/inputs"
DEFAULT_OUTPUTS = REPO_ROOT / "artifacts/outputs"
TIME_BUDGET_S = 18 * 60  # hard limit is 20 min for all cases; keep headroom


@dataclass
class TestCase:
    name: str  # test_case_<n>
    path: Path
    description: str  # contents of description.md
    views: list[Path]  # images/view_0_front.png ... view_7_iso_back_left_bottom.png
    context: Path | None  # context.png, only present for parts taken from an assembly


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUTS)
    return parser.parse_args()


def load_test_cases(input_dir: Path) -> list[TestCase]:
    test_cases = []
    for case_dir in input_dir.glob("test_case_*"):
        if not (case_dir / "description.md").is_file():
            continue
        context = case_dir / "context.png"
        test_cases.append(TestCase(
            name=case_dir.name,
            path=case_dir,
            description=(case_dir / "description.md").read_text(encoding="utf-8"),
            views=sorted((case_dir / "images").glob("view_*.png")),
            context=context if context.is_file() else None,
        ))
    return sorted(test_cases, key=lambda tc: int(tc.name.removeprefix("test_case_")))


def fallback_box(case: TestCase) -> cq.Shape:
    try:
        return cq.Solid.makeBox(*parse_facts(case.path / "facts.json")["bbox"])
    except Exception:
        return cq.Solid.makeBox(10, 10, 10)


def main(args):
    start = time.time()
    print("Initialising agentic workflow (V0: lazy coder)")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = load_test_cases(args.input_dir)

    # Safety net first: a valid box for every case, so nothing is ever missing.
    for case in cases:
        export_step(fallback_box(case), args.output_dir / f"{case.name}.stp")

    # LLM coder in the background (I/O bound; its CAD work runs in subprocesses).
    import shutil
    import tempfile
    import threading
    import llm_coder
    llm_results = {}
    llm_work = Path(tempfile.mkdtemp(prefix="llm_work_"))
    llm_thread = threading.Thread(
        target=lambda: llm_coder.run_all([c.path for c in cases], llm_work,
                                         start + TIME_BUDGET_S - 150, results=llm_results),
        daemon=True)
    llm_thread.start()

    for case in cases:
        if time.time() - start > TIME_BUDGET_S:
            print(f"time budget reached, keeping the fallback for {case.name}")
            continue
        t0 = time.time()
        try:
            part, how = lazy_part(case.path)
            export_step(part, args.output_dir / f"{case.name}.stp")
            print(f"{case.name}: {how} in {time.time() - t0:.1f} s")
        except Exception as e:
            print(f"{case.name}: lazy coder failed ({e.__class__.__name__}: {e}), keeping the fallback box")

    # Wait for the LLM coder, then keep whichever build scores higher on the proxy.
    llm_thread.join(timeout=max(1, start + TIME_BUDGET_S - 120 - time.time()))
    for case in cases:
        llm_score, llm_step = llm_results.get(case.name, (0.0, None))
        if not llm_step:
            continue
        out = args.output_dir / f"{case.name}.stp"
        try:
            current = llm_coder.score_step(out, case.path, timeout=60)
        except Exception:
            current = 0.0
        pick = "llm" if llm_score > current else "lazy"
        if pick == "llm":
            shutil.copy(llm_step, out)
        print(f"{case.name}: llm {llm_score:.3f} vs lazy/fallback {current:.3f} -> {pick}")

    print(f"Pipeline generated all CAD designs in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main(parse_args())
