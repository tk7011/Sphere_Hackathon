"""Tested helpers every generated script gets for free: the sandbox defines them, the coder prompt shows this source."""
import cadquery as cq


def cyl_ends(a, b, d):
    """Cylinder of diameter d from point a to point b; any direction, also slanted axes ("ends")."""
    a, b = cq.Vector(*a), cq.Vector(*b)
    return cq.Workplane("XY").add(cq.Solid.makeCylinder(d / 2, (b - a).Length, a, b - a))


def cyl(centre, axis, span, d):
    """Cylinder of diameter d on axis "X", "Y" or "Z" through centre, from span[0] to span[1] along that axis."""
    i = "XYZ".index(axis)
    a, b = list(centre), list(centre)
    a[i], b[i] = span
    return cyl_ends(a, b, d)
