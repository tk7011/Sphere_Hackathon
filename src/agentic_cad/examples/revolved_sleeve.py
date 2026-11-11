import cadquery as cq

# Flanged sleeve, axis along X: bore d20, body d40 x 30 long, flange d60 x 5 at the -X end.
# Bounding box 35 x 60 x 60, so the axis sits at Y = 30, Z = 30.
R_BORE, R_BODY, R_FLANGE = 10.0, 20.0, 30.0
# Half profile in the XY plane as (x, radius), revolved about the X axis.
profile = [(0, R_BORE), (0, R_FLANGE), (5, R_FLANGE), (5, R_BODY), (35, R_BODY), (35, R_BORE)]
result = cq.Workplane("XY").polyline(profile).close().revolve(360, (0, 0, 0), (1, 0, 0))
result = result.translate((0, R_FLANGE, R_FLANGE))  # minimum corner of the bounding box to the origin

try:  # chamfer on the outer edge of the +X end
    result = result.faces(">X").edges("%CIRCLE").edges(cq.selectors.RadiusNthSelector(1)).chamfer(1.0)
except Exception:
    pass
