import numpy as np
import pytest

from agentic_cad import render
from conftest import INPUTS, bushing, facts, valve


def ious(shape, n: int) -> dict:
    box = facts(n)["bounding_box_mm"]
    mesh = render.tessellate(shape.val())
    return {view: render.iou(render.render(mesh, view, (box["x"], box["y"], box["z"]))[1],
                             render.input_mask(INPUTS / f"test_case_{n}" / "images" / f"{view}.png"))
            for view in render.VIEWS}


def test_cameras_and_framing_match_the_inputs():
    """The hand-built bushing must land on the reference silhouette in all 8 views."""
    result = ious(bushing(), 3)
    assert min(result.values()) > 0.97, result


def test_mirrored_parts_score_lower():
    """Handedness: flange at the wrong X end / valve head at the wrong Y end must show in the silhouettes."""
    good, flipped = ious(bushing(), 3), ious(bushing().mirror("YZ", (10.795, 0, 0)), 3)
    assert flipped["view_0_front"] < good["view_0_front"] - 0.005, (good, flipped)
    assert flipped["view_6_iso_front_right_top"] < good["view_6_iso_front_right_top"] - 0.05, (good, flipped)
    good, flipped = ious(valve(), 2), ious(valve().mirror("XZ", (0, 42.775, 0)), 2)
    for view in ("view_2_left", "view_3_right", "view_4_top", "view_5_bottom"):
        assert flipped[view] < good[view] - 0.1, (view, good[view], flipped[view])
    for view in ("view_6_iso_front_right_top", "view_7_iso_back_left_bottom"):  # the iso views show it best
        assert good[view] > 0.95 and flipped[view] < 0.3, (view, good[view], flipped[view])


def test_right_handed_cameras():
    for view in render.VIEWS:
        right, up, look = render.camera(view)
        assert np.allclose(np.cross(right, up), -look)  # image x cross image y points at the viewer


def test_diff_and_panel():
    a = np.zeros((4, 4), bool)
    b = a.copy()
    a[0, 0] = a[1, 1] = b[1, 1] = b[2, 2] = True
    px = np.asarray(render.diff(a, b))
    assert tuple(px[0, 0]) == (220, 40, 40) and tuple(px[2, 2]) == (40, 80, 220) and tuple(px[1, 1]) == (200, 200, 200)
    assert render.iou(a, b) == pytest.approx(1 / 3)
    view = INPUTS / "test_case_3" / "images" / "view_0_front.png"
    shot, mask = render.render(render.tessellate(bushing().val()), "view_0_front", (21.59, 132.08, 132.08))
    assert render.panel(view, shot, mask).size == (1536, 512)
