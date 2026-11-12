"""Run a generated CadQuery script in its own process with a timeout and export `result` as STEP."""
import subprocess
import sys
from pathlib import Path

from . import config


def run_script(code: str, workdir: Path, tag: str, timeout: float = config.SCRIPT_TIMEOUT_S):
    """Returns (step_path, "") on success, (None, error text) otherwise."""
    script, step = workdir / f"{tag}.py", workdir / f"{tag}.stp"
    script.write_text(code, encoding="utf-8")
    step.unlink(missing_ok=True)
    try:
        proc = subprocess.run([sys.executable, "-m", "agentic_cad.sandbox", str(script), str(step)],
                              cwd=workdir, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"the script timed out after {timeout:.0f} s"
    if proc.returncode or not step.is_file():
        return None, (proc.stderr or proc.stdout)[-1500:] or "the script produced no solid"
    return step, ""


def _child(script: str, step: str) -> None:
    import cadquery as cq

    from agentic_cad import helpers

    scope = {"__name__": "__main__", "cyl": helpers.cyl, "cyl_ends": helpers.cyl_ends}
    exec(compile(Path(script).read_text(encoding="utf-8"), script, "exec"), scope)
    if "result" not in scope:
        sys.exit("the script must assign the final solid to a variable named `result`")
    cq.exporters.export(_one_solid(cq, scope["result"]), step, exportType="STEP")


def _one_solid(cq, result):
    """Several bodies -> fuse them; still disjoint (a floating feature) -> keep the largest by volume."""
    shapes = result.vals() if isinstance(result, cq.Workplane) else [result]
    solids = [s for shape in shapes if hasattr(shape, "Solids") for s in shape.Solids()]
    if len(solids) <= 1:
        return result
    try:
        parts = solids[0].fuse(*solids[1:]).clean().Solids()
    except Exception:
        parts = solids
    return max(parts, key=lambda s: s.Volume())


if __name__ == "__main__":
    _child(sys.argv[1], sys.argv[2])
