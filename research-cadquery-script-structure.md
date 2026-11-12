# How should a generated CadQuery script be structured?

Checked on 12 Nov 2026 against the CadQuery 2.8 docs, the build123d docs and the arXiv papers listed
at the end. All CadQuery sketches below ran against the CadQuery 2.8.0 in `.venv`; the build123d
sketches did not run (build123d is not installed).

## TL;DR for this pipeline

Keep the current style (approach 2: one flat, stepwise script) and tighten it, rather than moving to
feature classes:

1. **One block per checklist id.** Every `H*`, `B*` and `F*` of the checklist gets its own short block
   headed `# H1: ...`, building one tool body and doing one `cut`/`union`. Feedback from the
   validator and the eyes already names ids, so "change only H3" maps to one block of code.
2. **Order:** base body, unions, cuts, then fillets and chamfers, each in its own `try/except`.
   This matches both CadQuery's own examples and build123d's advice to delay fillets
   ([build123d tips](https://build123d.readthedocs.io/en/latest/tips.html)).
3. **Optional, the cheapest robustness gain:** give the coder a fixed 5-line `cyl(centre, axis, span, d)`
   helper in the prompt (approach 3). It removes the `"XZ"` → `-Y` sign trap that `coder.md`
   currently explains in prose, and the exact cylinders of `facts.json` become one-liners copied
   from the checklist.
4. **Do not** make the model write feature classes (approach 4) or a JSON-only spec (approach 6) for
   the whole part. Classes add boilerplate and indirection with no training prior. A JSON spec
   cannot express the free-form base bodies that score most. The deterministic half of approach 6
   already exists (`scripts/facts_tools.py`: `cut_holes`, `build_from_facts`) and can stay the
   fallback and a post-pass.

## Comparison

Ratings: ++ strong, + good, o neutral, - weak.

| # | Approach | (a) LLM generation | (b) targeted repair | (c) kernel robustness | (d) readability | Notes |
|---|---|---|---|---|---|---|
| 1 | Fluent single chain | + (the docs' and examples' main style) | - (one edit can break the whole chain; stack/context errors) | - (one failing fillet kills `result`; no per-step `try`) | + for short parts, - for long | Fine for 5-line parts, poor at 20+ features |
| 2 | Stepwise variables, one cut/union per feature | ++ (plain Python; `CAD-Recode` trains on this shape) | ++ (one block per feature) | + (fillets last, each in `try`) | ++ | **Current style. Keep.** |
| 3 | Helper functions + data list | + if the helper is given and fixed; - if the model must invent it | + (edit one list entry) | + (one tested code path for cylinders) | + | Best as a fixed preamble for the cylinders only |
| 4 | Feature classes + builder loop | - (boilerplate, no prior, more lines to get wrong) | o (edit one constructor; but bugs hide in `apply`) | + (sorting fillets last is automatic) | o | Pays off in a library (cq_gears, cq_warehouse), not in a throwaway script |
| 5a | CadQuery Sketch API | o (`finalize()`, `mode="s"`, workplane-origin traps) | + | + (2D fillets fail less) | + | Good for 2D profiles with many holes/fillets |
| 5b | `cadquery.func` free functions | o (new in 2.x, little training data; `box` is centred in XY) | + | + (no hidden stack) | + | Exists and works; adopt only if (2) keeps failing on stack errors |
| 5c | build123d builder / algebra mode | - (another library, weaker prior in open models, needs the sandbox) | + | + | ++ | Would need a library swap; no gain for us |
| 5d | `cq.Assembly` | n/a | n/a | n/a | n/a | For multi-part assemblies; we need one solid |
| 6 | JSON spec + deterministic builder | ++ for what the schema covers | ++ | ++ | + | Cannot express free-form bodies; already used for the exact cylinders |

## 1. Fluent single chain

CadQuery's primer treats the `Workplane` as "the part" and its methods as operations on it
([primer, API layers](https://cadquery.readthedocs.io/en/latest/primer.html)). The design principles
favour scripts that read like a verbal description and features placed relative to other features
([design principles](https://cadquery.readthedocs.io/en/latest/designprinciples.html)).

```python
result = (cq.Workplane("XY").box(80, 50, 10, centered=False)
          .faces(">Z").workplane(origin=(0, 0, 10))
          .pushPoints([(10, 10), (70, 10), (10, 40), (70, 40)]).hole(6.0)
          .edges("|Z").fillet(2.0))
```

Against: the primer itself says long single-line chains are harder to debug than stepping through
the operations ([primer](https://cadquery.readthedocs.io/en/latest/primer.html)). A fillet in the chain
cannot sit in its own `try`. CADCodeVerify's repair example fails on a chain with
"Cannot find a solid on the stack or in the parent chain"
([arXiv 2410.05340](https://arxiv.org/html/2410.05340v2)). Text2CAD-Bench's system prompt warns
against `.fillet()`/`.chamfer()` before a solid exists ([arXiv 2605.18430](https://arxiv.org/html/2605.18430v1)).
Both are stack and context errors that the stepwise style avoids.

A trap we hit while checking: after `.faces(">Z").workplane()` with no `origin`, local coordinates
start at the projected global origin, so points meant to be relative to the face centre (`(-30, -15)`)
land outside the part and silently cut nothing. Explicit `origin=` (as `coder.md` says) avoids it.

## 2. Stepwise body building (current examples)

`src/agentic_cad/examples/*.py` already do this: a base body, then one `result = result.cut(...)` or
`.union(...)` per feature, fillets last in `try/except`.

```python
import cadquery as cq
result = cq.Workplane("XY").box(80, 50, 10, centered=False)            # base: bounding box 80 x 50 x 10

# B1: boss on top, d16, Z 10..16
result = result.union(cq.Workplane("XY", origin=(60, 25, 10)).circle(8).extrude(6))

# H1: 4 through-holes d6 along Z
result = result.cut(cq.Workplane("XY").pushPoints([(10, 10), (70, 10), (10, 40), (70, 40)])
                    .circle(3).extrude(10))

# F1: fillet vertical outer edges r2
try:
    result = result.edges("|Z").fillet(2.0)
except Exception:
    pass
```

Why it fits (a)–(d): every statement is ordinary Python on a whole solid, so there is no hidden
selection state across features. One block per id makes "change only what the feedback asks" a
local edit. A failing fillet costs the fillet, not the part. CAD-Recode chose the same layout for its
generated code: import, workplanes, then sketch-extrude bodies combined by `union`, citing
interpretability and the LLM's existing Python knowledge
([arXiv 2412.14042](https://arxiv.org/html/2412.14042v2)).

Small upgrade: CadQuery's free-function docs advise against booleans in a loop and suggest cutting
one compound of tools instead ([free function API](https://cadquery.readthedocs.io/en/latest/free-func.html)).
`pushPoints(...).circle().extrude()` already builds a single multi-body tool per hole group.

## 3. Helper functions driven by a data list

```python
def cyl(centre, axis, span, d):           # one cylinder over its exact span, any principal axis
    plane = {"X": "YZ", "Y": "XZ", "Z": "XY"}[axis]
    o = list(centre); o["XYZ".index(axis)] = span[0]
    L = span[1] - span[0]
    return cq.Workplane(plane, origin=tuple(o)).circle(d / 2).extrude(-L if axis == "Y" else L)  # "XZ" normal is -Y

result = result.cut(cyl((10, 10, 5), "Z", (0, 10), 6.0))    # H1
result = result.union(cyl((40, 25, 0), "Y", (0, 60), 8.0))  # B1 -> Y from 0 to 60, checked
```

The checklist already gives each cylinder as `centre` + axis span, which is this helper's signature.
If the helper is a fixed, tested preamble in the prompt, the model only copies numbers, and the
`"XZ"` sign rule moves out of the model's hands. If the model has to write the helper itself, a bug
in it breaks every feature at once. Slanted axes ("ends") still need a hand-written block.

## 4. Feature classes + builder loop

```python
@dataclass
class Hole:
    centre: tuple; axis: str; span: tuple; d: float
    def apply(self, body): return body.cut(cyl(self.centre, self.axis, self.span, self.d))

@dataclass
class Fillet:
    sel: str; r: float
    def apply(self, body):
        try: return body.edges(self.sel).fillet(self.r)
        except Exception: return body

for f in sorted(features, key=lambda f: isinstance(f, Fillet)):   # fillets last
    body = f.apply(body)
```

This is the pattern of CAD libraries, not of part scripts. In cq_gears a `SpurGear(...)` object only
precalculates parameters, and `cq.Workplane("XY").gear(spur_gear)` builds the solid
([cq_gears README](https://github.com/meadiode/cq_gears)). cq_warehouse offers parts as classes such as
`SocketHeadCapScrew` and `SingleRowDeepGrooveBallBearing`
([cq_warehouse docs](https://cq-warehouse.readthedocs.io/en/latest/)). Those classes are written once
by humans and reused many times. Our scripts are written once by a model and thrown away, so:

- (a) The model must write the class boilerplate correctly before any geometry happens. That is
  more lines, and Text2CAD-Bench shows invalidity rising with code length and complexity
  (about 8 lines at L1, 71 at L3) ([arXiv 2605.18430](https://arxiv.org/html/2605.18430v1)).
- (b) The geometry that the feedback criticises sits in `apply`, away from the numbers.
- (c) The one real gain, fillets sorted last, is a convention that approach 2 already enforces.
- No paper we found trains or prompts on this style; they all use flat CadQuery scripts.

Use it only if the pipeline, not the model, owns the classes. That is then approach 6.

## 5. Other library styles

**CadQuery Sketch API.** It has face-based, edge-based and (experimental) constraint-based sketches,
with `mode="s"` to subtract and `.finalize()` to return to the Workplane
([Sketch docs](https://cadquery.readthedocs.io/en/latest/sketch.html)). It is useful for a 2D profile
with holes and corner fillets, which build123d's tips say fail less in 2D than in 3D
([build123d tips](https://build123d.readthedocs.io/en/latest/tips.html)). CAD-Recode's code uses it
(`w.sketch().circle(40).circle(30, mode='s')`) ([arXiv 2412.14042](https://arxiv.org/html/2412.14042v2)).

```python
result = (cq.Workplane("XY").box(80, 50, 10, centered=False)
          .faces(">Z").workplane(origin=(0, 0, 10))
          .sketch().push([(10, 10), (70, 40)]).circle(3).finalize()
          .cutThruAll())
```

**CadQuery free function API (`cadquery.func`).** It exists in 2.8 and has no hidden state, but
may be more verbose ([free function API](https://cadquery.readthedocs.io/en/latest/free-func.html)).
Booleans are operators (`+`, `-`, `*`, `/`) or `fuse`/`cut`/`intersect`/`split`, and the docs call the
history tracking experimental. The primer puts it one layer below the fluent API, which calls it
"under the hood" ([primer](https://cadquery.readthedocs.io/en/latest/primer.html)). Checked locally:
`box(w, l, h)` is centred in X/Y with Z from 0, unlike `Workplane.box(..., centered=False)`. A model
that mixes the two conventions misplaces the body.

```python
from cadquery.func import box, cylinder, fillet
plate = box(80, 50, 10).moved(cq.Location((40, 25, 0)))           # box is centred in XY
holes = [cylinder(6.0, 10).moved(cq.Location((x, y, 0))) for x, y in [(10, 10), (70, 40)]]
part = plate - cq.Compound.makeCompound(holes)
try:
    part = fillet(part, part.edges("|Z"), 2.0)
except Exception:
    pass
result = part   # a Solid, not a Workplane: check the sandbox accepts that
```

**build123d.** It replaces method chaining with context managers so that loops and variables work
normally ([introduction](https://build123d.readthedocs.io/en/latest/introduction.html)). Algebra mode
uses `+`/`-`/`&` on shapes and `*` for placement, and the two modes can be mixed
([algebra mode](https://build123d.readthedocs.io/en/latest/key_concepts_algebra.html)). Not run here.

```python
from build123d import *
with BuildPart() as p:                                   # builder mode
    Box(80, 50, 10, align=(Align.MIN, Align.MIN, Align.MIN))
    with Locations((10, 10, 10), (70, 40, 10)):
        Hole(radius=3)
part = Box(80, 50, 10, align=(Align.MIN,) * 3) - Pos(10, 10, 5) * Cylinder(3, 10)   # algebra mode
```

It is cleaner, but it means a new dependency in the image and sandbox. Every CadQuery paper below
also leans on the model's CadQuery prior, which build123d lacks.

**`cq.Assembly`** places and constrains several parts ([assemblies](https://cadquery.readthedocs.io/en/latest/assy.html)).
We need one solid, so it does not apply.

## 6. Declarative: LLM emits a JSON spec, code builds it

This style is the most robust where the schema reaches: no syntax errors, no API hallucination, and
a tested builder for every primitive. The pipeline already does it for the exact cylinders
(`facts_tools.cut_holes` / `build_from_facts`, used by `lazy_coder.py`). The limit is expressiveness:
pockets, ribs, revolved profiles and free-form outlines would each need a schema entry, and the
planner JSON already shows how loosely the model fills `params`. Evidence from the benchmarks points
the same way. In Text2CAD-Bench, models emitting DeepCAD-style command sequences instead of
CadQuery had much higher invalidity (DeepSeek-V3.2 L1: 13.3 % → 67.3 %). The domain model Text2CAD
had the lowest invalidity (about 2 %) but the worst geometry
([arXiv 2605.18430](https://arxiv.org/html/2605.18430v1)). A restricted, non-code output keeps the
part valid but can make it wrong.

**Hybrid worth considering:** code inserts the `H*`/`B*` blocks (approach 3 calls, numbers from
`facts.json`) into the script skeleton, and the model writes only the base body and the `F*`
features around them. The exact numbers then never pass through the model, which is the stated
aim of `features.py`.

## What the literature says about structure

- **CAD-Recode** (ICCV 2025): generated code is import → workplanes → sketch-extrude bodies joined by
  `union`. It was chosen for interpretability, editability and LLM Python priors. Invalidity is under 1 %
  with 10-sample selection, and 4.9–16.8 % without for a small model. Revolve and fillets are out of scope
  ([arXiv 2412.14042](https://arxiv.org/html/2412.14042v2)).
- **CADCodeVerify** (ICLR 2025): compile rate 96.5 % (GPT-4) vs 85 % (Gemini) vs 73.5 % (CodeLlama),
  with few-shot examples taken from the CadQuery docs. Failures are mostly syntax errors. Repeated
  refinement can *lower* compile rate for weaker models (CodeLlama 70 % → 47 % at the second round).
  Keep repair edits small and keep the best earlier candidate
  ([arXiv 2410.05340](https://arxiv.org/html/2410.05340v2)).
- **CAD-Coder** (NeurIPS 2025): SFT plus GRPO on CadQuery scripts with chain-of-thought planning
  before code. It picks CadQuery partly for its built-in geometric validation
  ([arXiv 2505.19713](https://arxiv.org/abs/2505.19713v3)). This matches our planner-then-coder split.
- **Text-to-CadQuery** (Xie & Ju 2025): fine-tuned on 170k CadQuery samples, with accuracy and
  executability scaling with model size ([arXiv 2505.06507](https://arxiv.org/abs/2505.06507v1)).
- **Text2CAD-Bench** (2026): invalidity rises from about 15 % (L1) to 70–90 % (L3), driven by sweep,
  loft and shell. Geometric prompts beat sequence prompts by 5–10 points on L1–L2. Known traps include
  non-existent `.cone()`/`.array()` and fillet before a solid exists
  ([arXiv 2605.18430](https://arxiv.org/html/2605.18430v1)).
- **CADSmith** (2026): inner execute-repair loop plus outer loop with kernel measurements (bounding
  box, volume, validity) and a VLM judge. Execution rate goes from 95 % to 100 % and mean Chamfer distance
  from 28.37 to 0.74 ([arXiv 2603.26512](https://arxiv.org/abs/2603.26512)). This is the same architecture
  as ours.
- None of these papers compares code *structures* (fluent vs stepwise vs classes) head-on. The
  evidence for approach 2 is indirect: every successful system emits flat CadQuery scripts.

## Sources

- CadQuery primer, API layers: https://cadquery.readthedocs.io/en/latest/primer.html
- CadQuery design principles: https://cadquery.readthedocs.io/en/latest/designprinciples.html
- CadQuery free function API: https://cadquery.readthedocs.io/en/latest/free-func.html
- CadQuery Sketch: https://cadquery.readthedocs.io/en/latest/sketch.html
- CadQuery assemblies: https://cadquery.readthedocs.io/en/latest/assy.html
- build123d introduction: https://build123d.readthedocs.io/en/latest/introduction.html
- build123d algebra mode: https://build123d.readthedocs.io/en/latest/key_concepts_algebra.html
- build123d tips: https://build123d.readthedocs.io/en/latest/tips.html
- cq_gears: https://github.com/meadiode/cq_gears
- cq_warehouse: https://cq-warehouse.readthedocs.io/en/latest/
- CAD-Recode: https://arxiv.org/html/2412.14042v2
- CADCodeVerify / CADPrompt: https://arxiv.org/html/2410.05340v2
- CAD-Coder: https://arxiv.org/abs/2505.19713v3
- Text-to-CadQuery: https://arxiv.org/abs/2505.06507v1
- Text2CAD-Bench: https://arxiv.org/html/2605.18430v1
- CADSmith: https://arxiv.org/abs/2603.26512
