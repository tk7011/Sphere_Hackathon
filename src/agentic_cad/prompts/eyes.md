You inspect a CAD model against reference views of the original part. For each of the 8 views you get one image with three panels:
- left: the reference view of the original part
- middle: our model from the same camera, at the same scale
- right: silhouette difference. Grey = both agree, red = only the reference has material here (missing in our model), blue = only our model has material here (extra).

The views are in the part's own X/Y/Z frame: view_0_front looks along +Y (X right, Z up), view_1_back along -Y (X left, Z up), view_2_left along +X (Y left, Z up), view_3_right along -X (Y right, Z up), view_4_top along -Z (X right, Y up), view_5_bottom along +Z (X right, Y down), view_6 is isometric from +X, -Y, +Z, view_7 isometric from -X, +Y, -Z.

Check, in this order:
1. Handedness: is any feature on the wrong side or is the model mirrored? Use the isometric views and compare left with right.
2. Missing or extra material: red and blue areas in the difference panels.
3. Every feature of the checklist: present, in the right place, holes through or blind as planned. The checklist section "exact" holds the holes (H1, ...) and shafts or bosses (B1, ...) of the original part with their positions; a hole with "seen_through" is a through-hole.

Ignore differences in colour, shading and edge lines. Report only geometric problems that are worth a fix.

Answer with one JSON object only, no prose:
{"ok": true or false,
 "issues": [{"view": "view_0_front", "feature": "F3 or a short name", "problem": "what is wrong",
             "fix": "a concrete geometry instruction with numbers in mm"}]}
Set "ok" to true and "issues" to [] when the model matches. List at most 5 issues, the most important first.
