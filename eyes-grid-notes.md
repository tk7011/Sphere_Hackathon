# Eyes: old vs grid variant

`src/agentic_cad/eyes_grid.py` is a drop-in alternative to `eyes.py` (same verdict shape: `ok`, `issues` with
`view / feature / problem / fix`). Nothing in the pipeline uses it yet; `tools/compare_eyes.py` measures both on the
same parts with the same model before we decide.

## What each one does

| | old `eyes.py` | new `eyes_grid.py` |
|---|---|---|
| calls per check | 1 | 12 on the first check of a part, then 6 (reference descriptions are cached) |
| what the model sees | all 8 views at once, each as reference, ours and silhouette diff side by side, plus checklist and proxy scores | one image per call: a single axis view on a labelled mm grid |
| who decides what is wrong | the model | code: it compares the two feature lists (holes, small slots, small bosses, outline) |
| location in the feedback | view + free text | view + grid cell + mm offset from the bounding-box centre |
| noise filter | none (max 5 issues) | an issue reaches the coder only if a second view sees it at the same 3D spot |
| isometric views | used | not used (no metric grid) |

## Why the change

A smaller test (Qwen3-VL 8B, 16 synthetic parts) showed three things. They may be weaker with Qwen3.8-27B, which is
what `compare_eyes.py` checks:

1. **Copying.** With reference and candidate in one prompt, the model described the reference and copied that
   description onto the candidate ("3 holes" in both when the candidate had 2). Describing each image alone fixed it.
2. **Comparing is better done in code.** Asked to compare, the model invented differences (e.g. "hole moved H7 -> H7").
   Matching two JSON lists with tolerances does not invent anything and costs nothing.
3. **Confirmation by a second view removes most noise.** Confirmed issues were correct every time in that test
   (7 of 11 defects confirmed, 0 false alarms on 3 identical parts).

Known blind spots: the model is poor at measuring (a 30 -> 18 mm bore looked the same). That is covered by
`validator.py`, which checks bounding box, volume, genus and hole diameters against `facts.json` exactly.

## Grid

- **Scale.** The grid is in mm on both images. `render.py` frames the candidate exactly like the inputs (same
  cameras, scale from the `facts.json` bounding box), so cell C4 is the same spot in both.
- **Cell size.** The cell is a round number of mm, chosen so the part spans about 12 cells.
- **Offset.** Lines are offset by half a cell, so features on a symmetry axis sit in a cell's centre and not on a line.

## Switching (only if the comparison says so)

Replace the `eyes.inspect(...)` call in `pipeline.py` (loop B) with
`eyes_grid.inspect(self.case, shots, left(), cache=self.eyes_cache)` and use `eyes_grid.is_ok / as_feedback`.
Create `self.eyes_cache = {}` in `Part.__init__` so the reference descriptions are reused between rounds.
