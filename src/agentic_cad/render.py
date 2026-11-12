"""Stage 4: the 8 input cameras, shaded views, silhouette masks and diffs. Pure Pillow/numpy, no OpenGL."""
import itertools
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# README camera table: view -> (looking along, up hint)
VIEWS = {
    "view_0_front": ((0, 1, 0), (0, 0, 1)),
    "view_1_back": ((0, -1, 0), (0, 0, 1)),
    "view_2_left": ((1, 0, 0), (0, 0, 1)),
    "view_3_right": ((-1, 0, 0), (0, 0, 1)),
    "view_4_top": ((0, 0, -1), (0, 1, 0)),
    "view_5_bottom": ((0, 0, 1), (0, -1, 0)),
    "view_6_iso_front_right_top": ((-1, 1, -1), (0, 0, 1)),
    "view_7_iso_back_left_bottom": ((1, -1, 1), (0, 0, 1)),
}
AXIS_VIEWS = list(VIEWS)[:6]
SIZE = 1024
FIT = 986 / 1024  # the inputs fit the projected bounding box into 986 of 1024 px, centred
COLOR = np.array([205, 164, 110])


def camera(view: str):
    look, hint = (np.array(v, float) for v in VIEWS[view])
    look /= np.linalg.norm(look)
    right = np.cross(look, hint)
    right /= np.linalg.norm(right)
    return right, np.cross(right, look), look


def tessellate(shape):
    """Triangle mesh centred on its own bounding box (position does not matter for the score)."""
    box = shape.BoundingBox()
    verts, tris = shape.tessellate(0.001 * max(box.xlen, box.ylen, box.zlen), 0.1)
    verts = np.array([v.toTuple() for v in verts])
    return verts - (verts.min(0) + verts.max(0)) / 2, np.array(tris)


def px_per_mm(view: str, bbox, size: int = SIZE) -> float:
    """Scale of an input view: its projected facts.json bounding box fills FIT of the image."""
    right, up, _ = camera(view)
    corners = np.array(list(itertools.product(*[(0, d) for d in bbox])))
    return size * FIT / max(np.ptp(corners @ right), np.ptp(corners @ up))


def render(mesh, view: str, bbox, size: int = SIZE):
    """Shaded image and silhouette mask, framed like the inputs: by the facts.json bounding box."""
    verts, tris = mesh
    right, up, look = camera(view)
    scale = px_per_mm(view, bbox, size)
    xy = np.stack([size / 2 + (verts @ right) * scale, size / 2 - (verts @ up) * scale], axis=1)[tris]
    tri3 = verts[tris]
    normals = np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    for poly in xy.reshape(-1, 6).tolist():
        draw.polygon(poly, fill=255)

    # shortcut: painter's algorithm (far to near, back faces culled) instead of a z-buffer; interlocking
    # faces can overdraw wrongly. Only the VLM looks at this image, scores use the mask. Upgrade if it misleads.
    light = -look + 0.5 * up + 0.3 * right
    shade = 0.35 + 0.65 * np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)
    colors = (COLOR * shade[:, None]).astype(int).tolist()
    facing = normals @ look < 0
    polys = xy.reshape(-1, 6).tolist()
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    for i in np.argsort(-(tri3.mean(axis=1) @ look)).tolist():
        if facing[i]:
            draw.polygon(polys[i], fill=tuple(colors[i]))
    return image, np.asarray(mask) > 0


def input_mask(path: Path, size: int = SIZE) -> np.ndarray:
    """A pixel belongs to the part if it is not near-white."""
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size))
    return np.asarray(img).min(axis=2) < 245


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def diff(reference: np.ndarray, ours: np.ndarray) -> Image.Image:
    """Grey = both, red = only in the reference (material missing), blue = only ours (extra material)."""
    img = np.full((*reference.shape, 3), 255, np.uint8)
    img[reference & ours] = (200, 200, 200)
    img[reference & ~ours] = (220, 40, 40)
    img[~reference & ours] = (40, 80, 220)
    return Image.fromarray(img)


def panel(input_path: Path, shot: Image.Image, mask: np.ndarray, cell: int = 512) -> Image.Image:
    """reference | ours | diff, side by side: one image per view for the Eyes."""
    tiles = [Image.open(input_path).convert("RGB"), shot, diff(input_mask(input_path), mask)]
    out = Image.new("RGB", (3 * cell, cell), "white")
    for i, tile in enumerate(tiles):
        out.paste(tile.resize((cell, cell)), (i * cell, 0))
    return out
