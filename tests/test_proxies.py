import pytest

from agentic_cad.proxies import score

FACTS = {"bounding_box_mm": {"x": 100.0, "y": 50.0, "z": 20.0}, "volume_mm3": 80000.0, "through_holes_genus": 4}


def test_exact_part_scores_one():
    assert score((100, 50, 20), 80000, 4, [1.0] * 6, FACTS)["total"] == 1.0


def test_dimensions_2_percent_off_loses_10_percent_and_20_percent_loses_all():
    assert score((102, 51, 20.4), 80000, 4, [1.0], FACTS)["dimensions"] == pytest.approx(0.9)
    assert score((120, 60, 24), 80000, 4, [1.0], FACTS)["dimensions"] == 0.0


def test_holes():
    assert score((100, 50, 20), 80000, 3, [1.0], FACTS)["holes"] == 0.75
    assert score((100, 50, 20), 80000, 0, [1.0], FACTS)["holes"] == 0.0
    no_holes = {**FACTS, "through_holes_genus": 0}
    assert score((100, 50, 20), 80000, 0, [1.0], no_holes)["holes"] == 1.0
    assert score((100, 50, 20), 80000, 1, [1.0], no_holes)["holes"] == 0.0


def test_weights_and_bounding_box_candidate():
    s = score((100, 50, 20), 100000, 0, [0.8] * 6, FACTS)  # the fallback box: full size, no holes
    assert s == {"volume": 0.75, "surface": 0.8, "dimensions": 1.0, "holes": 0.0, "total": 0.665}
    assert score((100, 50, 20), 80000, 4, [], FACTS)["surface"] == 0.0  # no views to compare
