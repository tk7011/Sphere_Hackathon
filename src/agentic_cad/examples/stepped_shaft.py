import cadquery as cq

# Stepped shaft along Z: d30 x 40, d20 x 60, d12 x 25, with a d6 cross hole along X through the middle step.
# Bounding box 30 x 30 x 125, axis at X = 15, Y = 15.
steps = [(30.0, 40.0), (20.0, 60.0), (12.0, 25.0)]  # (diameter, length), bottom to top
result, z = None, 0.0
for d, length in steps:
    body = cq.Workplane("XY", origin=(15.0, 15.0, z)).circle(d / 2).extrude(length)
    result = body if result is None else result.union(body)
    z += length

cross_hole = cq.Workplane("YZ", origin=(0.0, 15.0, 70.0)).circle(3.0).extrude(30.0)  # "YZ" extrudes along +X
result = result.cut(cross_hole)  # through: genus 1

try:
    result = result.faces(">Z").edges().chamfer(1.0)
except Exception:
    pass
