"""Stage 0: a bounding-box solid from facts.json, so no part ever scores 0."""
from pathlib import Path

import cadquery as cq


def write_box(bbox: tuple[float, float, float], path: Path) -> None:
    cq.exporters.export(cq.Workplane().box(*bbox, centered=False), str(path), exportType="STEP")
