"""The feature sheet on the practice parts: facts.json stays exact, the silhouettes are read in mm."""
import cadquery as cq
import pytest

from agentic_cad import features
from agentic_cad.io import load_cases
from conftest import INPUTS

CASES = {c.name: c for c in load_cases(INPUTS)}
GROUPS = ("cylindrical_holes_and_bores", "cylindrical_shafts_and_bosses")


def sheet(n: int) -> dict:
    return features.read(CASES[f"test_case_{n}"])


@pytest.mark.parametrize("name", CASES)
def test_no_fact_is_lost_or_changed(name):
    facts, exact = CASES[name].facts, features.read(CASES[name])["exact"]
    for key, value in facts.items():
        if key.startswith("_"):
            continue
        if key not in GROUPS:
            assert exact[key] == value, key
            continue
        assert len(exact[key]) == len(value)
        for ours, raw in zip(exact[key], value):
            assert [p["centre"] for p in ours["at"]] == raw["centres"]
            assert {k: v for k, v in ours.items() if k in raw} == {k: v for k, v in raw.items() if k != "centres"}


def test_hole_span_face_and_see_through_opening():
    s = sheet(1)  # plate 19 x 14 (+5 rib) x 50.8 with two 6.75 holes along Y through the 14 mm plate
    hole = s["exact"]["cylindrical_holes_and_bores"][0]
    assert hole["id"] == "H1"
    assert hole["at"][0] == {"centre": [9.5, 7.0, 6.35], "Y": [0.0, 14.0], "reaches": ["Y=0"],
                             "seen_through": "view_0_front"}
    front = s["measured"]["views"]["view_0_front"]
    assert front["plane"] == "XZ" and front["outline"]["shape"] == "rectangle"
    assert front["outline"]["x"] == pytest.approx([0, 19.0], abs=0.2)
    assert front["outline"]["z"] == pytest.approx([0, 50.8], abs=0.2)
    low, high = sorted(front["openings"], key=lambda o: o["centre"]["z"])
    assert (low["centre"]["x"], low["centre"]["z"]) == pytest.approx((9.5, 6.35), abs=0.2)
    assert high["centre"]["z"] == pytest.approx(44.45, abs=0.2)
    assert low["diameter"] == pytest.approx(6.75, abs=0.3) and low["is"] == ["H1"]
    assert s["measured"]["views"]["view_4_top"]["openings"] == []  # nothing to see through along Z


def test_revolved_part_and_coaxial_bosses():
    s = sheet(2)  # poppet valve: head and stem on one Y axis
    assert s["measured"]["revolved_about"] == "Y"
    outline = s["measured"]["views"]["view_0_front"]["outline"]
    assert outline["shape"] == "circle" and outline["diameter"] == pytest.approx(53.34, abs=0.4)
    (stack,) = s["exact"]["coaxial"]
    assert stack["axis"] == "Y" and stack["line"] == {"x": 26.67, "z": 26.67}
    assert [(m["id"], m["kind"], m["diameter"]) for m in stack["members"]] == [("B1", "boss", 53.34), ("B2", "boss", 6.36)]
    assert stack["members"][0]["Y"] == [0.0, 1.27]
    assert "revolved_about" not in sheet(1)["measured"]


def test_stepped_bore_mixed_lengths_and_oblique_axis():
    exact = sheet(7)["exact"]
    stack = next(c for c in exact["coaxial"] if c["line"] == {"x": 85.65, "z": 64.39})
    assert [m["diameter"] for m in stack["members"]] == [18.0, 29.0, 60.0, 65.0, 68.5]  # in order along Y
    holes = {h["diameter"]: h for h in exact["cylindrical_holes_and_bores"]}
    assert "Y" not in holes[8.5]["at"][0]  # lengths 20 and 24: which hole has which is not stated
    oblique = holes[4.5]["at"][0]
    assert "ends" in oblique and len(oblique["ends"][0]) == 3


def test_part_without_views_still_gets_the_exact_facts():
    case = CASES["test_case_1"]
    s = features.read(type(case)(case.name, case.description, case.facts, {}, None))
    assert s["measured"]["views"] == {} and s["exact"]["cylindrical_holes_and_bores"][0]["at"][0]["Y"] == [0.0, 14.0]


def test_outline_points_are_a_profile_on_the_workplane_named_by_plane():
    """coder.md promises this: plane "YZ" -> cq.Workplane("YZ"), "XZ" -> cq.Workplane("XZ") with a negative extrude."""
    views = sheet(1)["measured"]["views"]
    side = views["view_3_right"]
    assert side["plane"] == "YZ" and side["outline"]["shape"] == "polygon"
    box = cq.Workplane("YZ").polyline(side["outline"]["points"]).close().extrude(19.0).val().BoundingBox()
    assert (box.xmin, box.xmax) == pytest.approx((0, 19.0)) and box.ymax == pytest.approx(19.0, abs=0.2)
    assert box.zmax == pytest.approx(50.8, abs=0.2)
    front = sheet(4)["measured"]["views"]["view_0_front"]
    assert front["plane"] == "XZ"
    box = cq.Workplane("XZ").polyline(front["outline"]["points"]).close().extrude(-10.0).val().BoundingBox()
    assert (box.ymin, box.ymax) == pytest.approx((0, 10.0))
    assert box.xlen == pytest.approx(CASES["test_case_4"].bbox[0], rel=0.02)
