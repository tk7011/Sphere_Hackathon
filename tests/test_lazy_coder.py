"""The lazy coder's prisms: an inner contour of a silhouette becomes a tunnel through the whole part unless it is filled."""
import runpy
from pathlib import Path

import numpy as np
import pytest

from agentic_cad import validator

SCRIPTS = Path(__file__).parent.parent / "scripts"


def test_fill_holes_drops_the_inner_contours(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    prism = runpy.run_path(str(SCRIPTS / "lazy_coder.py"))["_prism"]  # run_path: the pipeline tests stay without a lazy coder
    mask = np.zeros((100, 100), bool)
    mask[10:90, 10:90] = True
    mask[40:60, 40:60] = False  # a window in the silhouette
    bbox = (100.0, 100.0, 10.0)
    open_, filled = prism(mask, bbox, 0, 1, 2), prism(mask, bbox, 0, 1, 2, fill_holes=True)
    assert (validator.genus(open_), validator.genus(filled)) == (1, 0)
    assert filled.Volume() - open_.Volume() == pytest.approx(21 * 21 * 10, rel=0.1)  # the window, 20 px plus its rim
