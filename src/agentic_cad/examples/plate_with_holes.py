import cadquery as cq

# Plate 80 x 50 x 10 with 4 through-holes along Z, one blind pocket from the top, a boss on top.
L, W, T = 80.0, 50.0, 10.0
plate = cq.Workplane("XY").box(L, W, T, centered=False)

result = plate.union(cyl([60.0, 25.0, 13.0], "Z", [10.0, 16.0], 16.0))  # B1: boss on top, Z 10..16

for x, y in [(10.0, 10.0), (70.0, 10.0), (10.0, 40.0), (70.0, 40.0)]:  # H1: 4 through-holes d6, genus 4
    result = result.cut(cyl([x, y, 5.0], "Z", [0.0, T], 6.0))

pocket = cq.Workplane("XY", origin=(25.0, 25.0, T - 4.0)).rect(20.0, 12.0).extrude(4.0)  # blind, 4 deep
result = result.cut(pocket)

try:  # fillets last, never fatal
    result = result.edges("|Z").edges(cq.selectors.BoxSelector((-1, -1, -1), (L + 1, W + 1, T + 1))).fillet(2.0)
except Exception:
    pass
