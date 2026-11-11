import cadquery as cq
import pytest

from agentic_cad import validator
from conftest import bushing, facts


def plate(holes: int) -> cq.Workplane:
    points = [(10 + 15 * i, 10) for i in range(holes)]
    part = cq.Workplane("XY").box(80, 20, 5, centered=False)
    return part.cut(cq.Workplane("XY").pushPoints(points).circle(3).extrude(5)) if holes else part


@pytest.mark.parametrize("shape, expected", [
    (plate(0), 0), (plate(1), 1), (plate(3), 3),
    (cq.Workplane("XY").sphere(5), 0),
    (cq.Workplane("XY").cylinder(10, 3), 0),
    (cq.Workplane(obj=cq.Solid.makeTorus(10, 2)), 1),
    (cq.Workplane("XY").box(20, 20, 5).faces(">Z").workplane().hole(4, 2), 0),  # blind hole
    (bushing(), 1),
])
def test_genus(shape, expected):
    assert validator.genus(shape.val()) == expected


def test_holes_are_counted_not_bosses_or_arcs():
    part = plate(2).union(cq.Workplane("XY", origin=(70, 10, 5)).circle(3).extrude(4))  # boss, same diameter
    part = part.edges("|Z").edges(">X").fillet(3)  # convex quarter arcs
    holes = validator.hole_cylinders(part.val())
    assert sorted(d for d, _ in holes) == [6.0, 6.0]
    assert all(abs(axis[2]) == 1 for _, axis in holes)


def test_hand_built_part_passes(step):
    rep = validator.validate(step(bushing()), facts(3))
    assert rep.ok, rep.feedback
    assert rep.volume == pytest.approx(177662.6, rel=1e-3)


def test_wrong_size_gives_exact_feedback(step):
    rep = validator.validate(step(bushing(outer=120.0)), facts(3))
    assert rep.solid_ok and not rep.ok
    assert "volume" in rep.feedback and "must be 177662.60" in rep.feedback


def test_missing_hole_and_wrong_genus(step):
    solid = cq.Workplane("YZ").circle(63.5).extrude(19.05).union(
        cq.Workplane("YZ", origin=(19.05, 0, 0)).circle(66.04).extrude(2.54))
    rep = validator.validate(step(solid), facts(3))
    assert "0 through-holes" in rep.feedback and "holes of diameter 76.2 along X: found 0, must be 1" in rep.feedback


def test_two_bodies_and_garbage_are_not_candidates(step, tmp_path):
    two = cq.Workplane("XY").box(1, 1, 1).add(cq.Workplane("XY", origin=(5, 0, 0)).box(1, 1, 1))
    assert "2 solids" in validator.validate(step(two), facts(3)).feedback
    mock = tmp_path / "mock.stp"
    mock.write_text("this is mock step content")
    assert not validator.validate(mock, facts(3)).solid_ok
