import json
from pathlib import Path

import cadquery as cq
import pytest

INPUTS = Path(__file__).resolve().parents[1] / "artifacts/inputs"

# Practice part 3 built by hand from its brief: sleeve along X, flange at the +X end.
BUSHING_SCRIPT = """import cadquery as cq
sleeve = cq.Workplane("YZ").circle(OUTER / 2).circle(38.1).extrude(19.05)
flange = cq.Workplane("YZ", origin=(19.05, 0, 0)).circle(66.04).circle(38.1).extrude(2.54)
result = sleeve.union(flange).translate((0, 66.04, 66.04))
"""


def facts(n: int) -> dict:
    return json.loads((INPUTS / f"test_case_{n}" / "facts.json").read_text())


def bushing(outer: float = 127.0) -> cq.Workplane:
    scope = {"OUTER": outer}
    exec(BUSHING_SCRIPT, scope)
    return scope["result"]


def valve() -> cq.Workplane:
    """Practice part 2 without its fillets: head at the -Y end, stem towards +Y."""
    body = cq.Workplane("XY").circle(26.67).extrude(1.27).union(cq.Workplane("XY").circle(3.18).extrude(85.55))
    return body.rotate((0, 0, 0), (1, 0, 0), -90).translate((26.67, 0, 26.67))


@pytest.fixture
def step(tmp_path):
    def export(shape, name="part.stp") -> Path:
        path = tmp_path / name
        cq.exporters.export(shape, str(path), exportType="STEP")
        return path
    return export
