"""Stage 5: our own estimate of the hidden score (Build Spec section 4). Not calibrated yet."""
WEIGHTS = {"volume": 0.30, "surface": 0.30, "dimensions": 0.20, "holes": 0.20}


def score(bbox, volume: float, genus: int, axis_ious: list[float], facts: dict) -> dict:
    want_box = facts["bounding_box_mm"]
    dims = [max(0.0, 1 - abs(got - want_box[a]) / want_box[a] / 0.20) for a, got in zip("xyz", bbox)]
    want_volume, want_holes = facts["volume_mm3"], facts["through_holes_genus"]
    if want_holes == 0:
        holes = 1.0 if genus == 0 else 0.0
    else:
        holes = max(0.0, 1 - abs(genus - want_holes) / want_holes)
    parts = {
        "volume": max(0.0, 1 - abs(volume - want_volume) / want_volume),
        "surface": sum(axis_ious) / len(axis_ious) if axis_ious else 0.0,  # mean silhouette IoU, 6 axis views
        "dimensions": sum(dims) / 3,
        "holes": holes,
    }
    parts["total"] = sum(WEIGHTS[k] * parts[k] for k in WEIGHTS)
    return {k: round(v, 4) for k, v in parts.items()}
