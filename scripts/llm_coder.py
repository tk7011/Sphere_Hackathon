"""LLM coder: a vision LLM writes CadQuery from the brief, the 8 views and facts.json.

Every attempt runs in a sandboxed subprocess (cad_runner.py), is scored with the team's strict proxy
(eval_tool + run_checks.harshest_score), and the numbers plus a silhouette-overlay image go back to
the model for repair. The best-scoring attempt is kept.

LLM endpoint (README rules): OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL.
Works with any OpenAI-compatible vision endpoint: vLLM on Brev, or Claude via
OPENAI_BASE_URL=https://api.anthropic.com/v1/ for development.

    python llm_coder.py <inputs_dir> <outputs_dir> [test_case_N ...]
"""
import base64
import copy
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "cad_runner.py"

MODEL = os.environ.get("OPENAI_MODEL", "")  # default (cheap) model, used for every call
# Last-resort escalation to a stronger (pricier) model: used only when a chain is stuck, i.e. its
# latest attempt did not improve and its best score is still below LLM_ESCALATE_BELOW.
# At most LLM_ESCALATE_MAX such calls per chain. Leave LLM_ESCALATE_MODEL empty to disable.
ESCALATE_MODEL = os.environ.get("LLM_ESCALATE_MODEL", "")
ESCALATE_BELOW = float(os.environ.get("LLM_ESCALATE_BELOW", "0.9"))
ESCALATE_MAX = int(os.environ.get("LLM_ESCALATE_MAX", "1"))
MAX_ITERS = int(os.environ.get("LLM_MAX_ITERS", "5"))
EXEC_TIMEOUT_S = int(os.environ.get("LLM_EXEC_TIMEOUT_S", "90"))
LLM_TIMEOUT_S = int(os.environ.get("LLM_TIMEOUT_S", "240"))
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "12000"))
# Only sent when set: some models (e.g. newer Claude) reject `temperature`; vLLM accepts it.
TEMPERATURE = float(os.environ["LLM_TEMPERATURE"]) if os.environ.get("LLM_TEMPERATURE") else None
IMG_PX = int(os.environ.get("LLM_IMG_PX", "768"))
GOOD_ENOUGH = float(os.environ.get("LLM_GOOD_ENOUGH", "0.97"))
# Plateau stop: once the best score is >= PLATEAU_MIN, stop a chain after PATIENCE attempts in a row
# that do not improve it (e.g. test_case_3 sat at 0.970 for 5 iterations on both chains).
PLATEAU_MIN = float(os.environ.get("LLM_PLATEAU_MIN", "0.95"))
PATIENCE = int(os.environ.get("LLM_PATIENCE", "2"))
# Restore the best state after this many failed runs in a row (instead of repairing forever).
MAX_FAILS_IN_ROW = int(os.environ.get("LLM_MAX_FAILS_IN_ROW", "2"))
# Hull chain: if the hull seed scores at least this, the model must EDIT it, not rebuild from scratch.
HULL_EDIT_MIN = float(os.environ.get("LLM_HULL_EDIT_MIN", "0.5"))
# Cases where some chain already reached GOOD_ENOUGH: the other chains of that case stop early.
CASE_DONE = {}
# Independent chains per case, run in parallel; the best result per case wins.
#   scratch: the model builds the part from nothing
#   hull:    the model starts from the lazy coder's visual hull (predefined as `hull`)
#   Repeat a kind for more independent tries; repeats are told to take a different construction
#   strategy, so they explore instead of duplicating (e.g. "scratch,hull,scratch,hull").
CHAINS = [c.strip() for c in os.environ.get("LLM_CHAINS", "scratch,hull").split(",") if c.strip()]

VARIANT_HINT = """\n\nDIVERSITY: other attempts at this part are running in parallel. Deliberately choose a
DIFFERENT construction strategy from the most obvious one (e.g. revolve a profile instead of stacking
primitives, sketch the side profile and extrude instead of boolean boxes, build from the cross-section
seen in another view). Same rules and sources of truth apply."""

VIEW_CAMERAS = {
    "view_0_front": "looking along +Y: X to the right, Z up",
    "view_1_back": "looking along -Y: X to the left, Z up",
    "view_2_left": "looking along +X: Y to the left, Z up",
    "view_3_right": "looking along -X: Y to the right, Z up",
    "view_4_top": "looking along -Z: X to the right, Y up",
    "view_5_bottom": "looking along +Z: X to the right, Y down",
    "view_6_iso_front_right_top": "isometric from +X, -Y, +Z",
    "view_7_iso_back_left_bottom": "isometric from -X, +Y, -Z",
}

SYSTEM = """You are an expert mechanical CAD engineer. You write CadQuery 2.x Python that builds ONE solid.

Coordinate frame (must match the views):
- Build the part in its own X/Y/Z frame with the bounding-box minimum corner at the origin, so every
  position in the brief and facts.json (mm from the min corner) can be used directly.
- Units are millimetres. Handedness matters: never mirror the part.

Sources, in order of trust:
1. facts.json: measured truth (bbox, volume, area, through-hole genus, every cylinder's diameter,
   axis, length and centre). Use these numbers exactly.
2. description.md: the design brief with exact feature dimensions.
3. The 8 orthographic views: topology, which side features are on, profiles not covered by numbers.

How you are scored: volume IoU with the hidden target, surface/contour match, bbox and feature
dimensions, and the exact number of through-holes (genus). So: get the main body volume right first,
then every hole (through vs blind matters for genus), then fillets/chamfers.

Code rules:
- `import cadquery as cq` (plus math/numpy if needed). No file I/O, no prints needed.
- Define every dimension as a named variable at the top.
- Assign the final solid to `result` (a cq.Workplane or cq.Shape).
- Robustness: build with boxes, sketches/polylines + extrude/revolve, boolean union/cut, and
  explicit cylinders (cq.Solid.makeCylinder(r, h, cq.Vector(base), cq.Vector(dir))) for holes on
  odd axes. Make cutters slightly longer than needed so cuts go fully through.
- Apply fillets/chamfers LAST, each in its own try/except, and keep a fillet only if the result is
  still valid (`if not new.val().isValid(): revert`). An invalid or multi-solid result scores 0.
- For very complex parts (hundreds of faces, freeform surfaces), model the main masses, bores and
  every through-hole first; small blends last. A valid simplified part beats a broken detailed one.
- Watch CadQuery plane normals: "XY" normal +Z, "YZ" normal +X, "XZ" normal -Y (extrude on XZ goes -Y).

Through-holes (genus) are pass/fail and worth 20 %: facts.json `through_holes_genus` and the brief's
"N through-passages" give the exact count of passages a string could go through.
- Only holes the brief calls "through" may break out; size their cutters longer than the part.
- Blind holes, pockets, recesses and counterbores stop at their stated depth: never let a cutter reach
  the opposite face or another cavity.
- Two holes or cavities that meet inside the part change the count; check where cutters intersect.
- Before replying, count the through-passages your script creates and make the total match.

NEVER optimise toward the scalar targets. facts.json volume and surface area are CHECKS, not targets:
- never put the target volume/area numbers in your code, never compute Volume()/Area() to steer a
  dimension, and never search/tune a parameter (loops, bisection) until a total matches;
- never add material, hollows, internal cavities or shells the brief does not describe. A part the
  brief calls solid stays solid inside, whatever the volume says.
If volume or area is off, the cause is a wrong or missing FEATURE: find it in the brief and views and
model it correctly. A part that matches the totals with misplaced material scores worse than an honest
part, because the real score measures 3D overlap with the true part, not totals.

{skills}
Reply format: a short plan (features with dimensions, max ~15 lines), then exactly ONE ```python
block containing the complete script. On repair turns, say what was wrong, then the full fixed script."""


try:
    from skills import SKILLS_DOC as _SKILLS_DOC
except Exception:  # noqa: BLE001
    _SKILLS_DOC = ""
SYSTEM = SYSTEM.replace("{skills}", _SKILLS_DOC if os.environ.get("LLM_SKILLS", "1") != "0" else "")


def _img_url(path, max_px=IMG_PX):
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _img(path, max_px=IMG_PX):
    return {"type": "image_url", "image_url": {"url": _img_url(path, max_px)}}


def first_message(case_dir):
    case_dir = Path(case_dir)
    parts = [{"type": "text", "text": "Build this part.\n\n# description.md\n"
              + (case_dir / "description.md").read_text(encoding="utf-8")
              + "\n\n# facts.json\n" + (case_dir / "facts.json").read_text(encoding="utf-8")
              + "\n\n# Views (orthographic, part frame)"}]
    for p in sorted((case_dir / "images").glob("view_*.png")):
        parts.append({"type": "text", "text": f"{p.stem}: {VIEW_CAMERAS.get(p.stem, '')}"})
        parts.append(_img(p))
    ctx = case_dir / "context.png"
    if ctx.is_file():
        parts.append({"type": "text", "text": "context.png: the part highlighted in orange inside its "
                      "assembly (for understanding its function only)."})
        parts.append(_img(ctx, 512))
    return {"role": "user", "content": parts}


def _targets_scalars(code, case_dir):
    """Name the facts.json totals (volume, area) whose value appears in the code, else ''."""
    try:
        facts = json.loads((Path(case_dir) / "facts.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return ""
    found = []
    if re.search(r"volume_mm3|surface_area_mm2", code):
        found.append("facts.json totals")
    for key, label in (("volume_mm3", "volume"), ("surface_area_mm2", "surface area")):
        v = facts.get(key)
        if not v or v < 1000:  # tiny values could collide with real dimensions
            continue
        ints = re.findall(r"\d+(?:\.\d+)?", code.replace("_", ""))
        if any(abs(float(n) - v) <= max(1.0, 0.002 * v) or abs(float(n) * 1000 - v) <= 0.002 * v
               for n in ints if float(n) > 50):
            found.append(f"{label} ({v:g})")
    return " and ".join(found)


HULL_INTRO = """STARTING POINT FOR THIS ATTEMPT: a solid named `hull` (cq.Solid) is ALREADY DEFINED in your
script's namespace, in the part frame (bbox min corner at the origin). Do not import or redefine it.
It is the visual hull: the front, top and right silhouettes extruded through the part and intersected
(plus holes from facts.json where unambiguous). Its outer outline is accurate to a pixel, but it is
SOLID wherever those three silhouettes cannot see a cavity: pockets, recesses, bores, undercuts,
slots, the inside of shells, and anything only visible from other views.
Start from it, e.g. `body = cq.Workplane().add(hull)`, then cut the missing cavities/bores/holes and add
or trim material so it matches the brief, facts.json and all 8 views. Its faces are faceted polygons
traced from pixels: never fillet or chamfer the hull's own edges (only edges of features you add).
{policy}
Current score and comparison of the hull alone:
"""

HULL_POLICY_EDIT = """EDIT, DON'T REWRITE: the hull alone already scores {seed:.3f}, so its envelope and dimensions are
largely right. On EVERY turn `result` must be built from `hull`:
- never rebuild the outer body from scratch or replace the hull with your own primitives;
- make the smallest changes that fix what the feedback shows: cut the cavities/bores/holes the hull
  is missing (BLUE regions), add only the material the RED regions show;
- change one or two features per turn, not the whole part; keep everything that already matches."""

HULL_POLICY_FREE = ("If you judge the hull a bad start for this part (it scores only {seed:.3f}), you may "
                    "build from scratch instead; say why.")


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return blocks[-1] if blocks else None


def run_sandbox(args, timeout):
    try:
        args = [a if a in ("exec", "score", "hull") else str(Path(a).resolve()) for a in map(str, args)]
        p = subprocess.run([sys.executable, str(RUNNER), *args], capture_output=True,
                           text=True, timeout=timeout, cwd=str(HERE))
    except subprocess.TimeoutExpired:
        return {"ok": False, "score": 0.0, "error": f"Timed out after {timeout} s (infinite loop or "
                "too-heavy boolean/fillet?). Simplify the construction."}
    for line in reversed(p.stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                break
    return {"ok": False, "score": 0.0, "error": f"Worker crashed (exit {p.returncode}):\n{p.stderr[-2000:]}"}


def score_step(step_path, case_dir, timeout=120):
    """Score an existing STEP with the same proxy the LLM loop uses (in a subprocess)."""
    with tempfile.TemporaryDirectory() as td:
        res = run_sandbox(["score", step_path, case_dir, Path(td) / "o.png"], timeout)
    return res.get("rank", res.get("score", 0.0)) if res.get("ok") else 0.0


def solve_case(case_dir, work_dir, deadline, client=None, log=print, chain="scratch", variant=1):
    """Run the generate/execute/score/repair loop for one chain.
    Returns (best_score, best_step_path or None)."""
    from openai import OpenAI
    case_dir, work_dir = Path(case_dir).resolve(), Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    client = client or OpenAI(timeout=LLM_TIMEOUT_S, max_retries=4)
    name = f"{case_dir.name}[{chain}{variant if variant > 1 else ''}]"
    messages = [{"role": "system", "content": SYSTEM}, first_message(case_dir)]
    if variant > 1:
        messages[1]["content"].append({"type": "text", "text": VARIANT_HINT})
    best = (0.0, None)
    seed = []  # extra sandbox arg: the hull STEP, for the hull chain
    seed_score = None  # proxy score of the hull seed (hull chain only)

    if chain == "hull":
        hull_step, hull_png = work_dir / "hull.stp", work_dir / "hull_overlay.png"
        res = run_sandbox(["hull", case_dir, hull_step, hull_png], 180)
        if res.get("ok"):
            seed = [hull_step]
            best = (float(res.get("rank", res["score"])), hull_step)  # the hull itself is a candidate
            shutil.copy(hull_step, work_dir / "best_hull_seed.stp")
            log(f"{name}: hull seed score {float(res['score']):.3f} (rank {best[0]:.3f})")
            seed_score = float(res["score"])
            policy = (HULL_POLICY_EDIT if seed_score >= HULL_EDIT_MIN else HULL_POLICY_FREE).format(seed=seed_score)
            extra = [{"type": "text", "text": HULL_INTRO.replace("{policy}", policy) + res["feedback"]
                      + "\n\nOverlay of the hull vs the target (GREY both, RED target-only = material "
                      "the hull lacks, BLUE hull-only = material to remove):"}]
            if hull_png.is_file():
                extra.append(_img(hull_png, 1024))
            messages[1]["content"] = messages[1]["content"] + extra
        else:
            log(f"{name}: no hull seed ({res.get('error', '?').splitlines()[0][:120]}); building from scratch")

    escalations_left = ESCALATE_MAX if ESCALATE_MODEL and ESCALATE_MODEL != MODEL else 0
    stuck = False  # set when an attempt fails or does not improve on the best
    best_score = seed_score or 0.0  # raw proxy score of the best attempt (best[0] is the rank)
    # Conversation state right after the best attempt's feedback. Every new attempt starts from here,
    # so a regression is thrown away instead of becoming the base of the next turn. Initially the
    # opening message (for the hull chain: the hull seed is the best so far).
    best_state = copy.deepcopy(messages)
    no_gain = 0       # scored attempts in a row that did not improve the best
    fails_in_row = 0  # failed runs in a row

    def restore(note):
        """Go back to the best state and tell the model why."""
        nonlocal messages
        messages = copy.deepcopy(best_state)
        last = messages[-1]
        if isinstance(last["content"], list):
            last["content"] = last["content"] + [{"type": "text", "text": "\n\n" + note}]
        else:
            last["content"] = last["content"] + "\n\n" + note

    for it in range(1, MAX_ITERS + 1):
        if time.time() > deadline - 30:
            log(f"{name}: deadline reached before iteration {it}")
            break
        if CASE_DONE.get(case_dir.name):
            log(f"{name}: another chain already solved this case, stopping")
            break
        t0 = time.time()
        model = MODEL
        if it > 1 and stuck and escalations_left > 0 and best[0] < ESCALATE_BELOW:
            model = ESCALATE_MODEL
            escalations_left -= 1
            log(f"{name}: stuck at {best[0]:.3f}, escalating iteration {it} to {model}")
        try:
            text, finish = _chat(client, messages, deadline, model)
        except Exception as e:  # noqa: BLE001
            if model != MODEL:  # escalation failed (quota, model name...): fall back to the default
                log(f"{name}: escalation call failed ({type(e).__name__}); retrying with {MODEL}")
                try:
                    text, finish = _chat(client, messages, deadline, MODEL)
                except Exception as e2:  # noqa: BLE001
                    log(f"{name}: LLM call failed on iteration {it}: {type(e2).__name__}: {e2}")
                    break
            else:
                log(f"{name}: LLM call failed on iteration {it}: {type(e).__name__}: {e}")
                break
        stuck = True  # cleared below only if this attempt improves on the best
        messages.append({"role": "assistant", "content": text})
        code = extract_code(text)
        if code is None:
            # Used to be silent: test_case_9[hull] lost iterations 1, 4 and 5 this way with no log line.
            cut = finish == "length"
            log(f"{name}: iter {it} returned no python block"
                + (" (reply cut off at the token limit)" if cut else f" (finish_reason={finish})"))
            messages.append({"role": "user", "content":
                ("Your reply was cut off at the token limit before the code block ended. Keep the plan "
                 "to at most 5 lines and return the complete script in exactly one ```python block."
                 if cut else
                 "No ```python block found. Reply with the full script in exactly one ```python block.")})
            continue

        gaming = _targets_scalars(code, case_dir)
        if gaming:
            log(f"{name}: iter {it} rejected (tunes toward {gaming})")
            messages.append({"role": "user", "content":
                f"REJECTED without running: your script uses the target {gaming} from facts.json to "
                "steer the geometry. That is not allowed: totals are checks, not targets, and the real "
                "score measures 3D overlap with the true part, so misplaced material is penalised. "
                "Remove every use of the target number(s) and any tuning loop; build each feature from "
                "the brief and views. Return the complete script."})
            continue

        code_path = work_dir / f"iter{it}.py"
        step_path = work_dir / f"iter{it}.stp"
        png_path = work_dir / f"iter{it}_overlay.png"
        code_path.write_text(code, encoding="utf-8")
        exec_budget = max(10, min(EXEC_TIMEOUT_S, deadline - time.time() - 10))
        res = run_sandbox(["exec", code_path, case_dir, step_path, png_path, *seed], exec_budget)

        if not res.get("ok"):
            fails_in_row += 1
            log(f"{name}: iter {it} failed ({time.time() - t0:.0f} s): {res['error'].splitlines()[0][:160]}")
            if fails_in_row >= MAX_FAILS_IN_ROW:
                fails_in_row = 0
                restore(f"Your last {MAX_FAILS_IN_ROW} scripts failed to run (last error: "
                        f"{res['error'].splitlines()[0][:300]}). They were discarded; you are back at your "
                        "best version above. Make one small, robust change to it and return the complete script.")
            else:
                messages.append({"role": "user", "content": "The script failed:\n```\n" + res["error"]
                                 + "\n```\nFix it and return the complete script."})
            continue
        fails_in_row = 0

        score = float(res["score"])
        rank = float(res.get("rank", score))  # harshest + small smooth tie-breaker
        log(f"{name}: iter {it} score {score:.3f} (rank {rank:.3f}, {time.time() - t0:.0f} s)")

        if seed_score is not None and abs(score - seed_score) < 1e-4:
            # test_case_9[hull] returned exactly the seed score twice: the edits did nothing.
            log(f"{name}: iter {it} is identical to the hull seed (no effective change)")
            restore("Your last script produced a part identical to the hull seed: none of your changes "
                    "had an effect. Check that `result` is the MODIFIED body (not `hull` itself), that "
                    "cutters actually intersect the part (positions in the part frame, long enough) and "
                    "that unions touch it. Return the complete script.")
            no_gain += 1
            continue

        if rank > best[0] + 0.005:
            stuck = False
        improved = rank > best[0]
        if improved:
            best, best_score = (rank, step_path), max(best_score, score)
            shutil.copy(code_path, work_dir / "best.py")
            no_gain = 0
        else:
            no_gain += 1
        if score >= GOOD_ENOUGH:
            CASE_DONE[case_dir.name] = True
            break
        if best_score >= PLATEAU_MIN and no_gain >= PATIENCE:
            log(f"{name}: plateau at {best_score:.3f} for {no_gain} attempts, stopping")
            break

        if not improved and rank < best[0] - 0.01:
            # Regression: discard this attempt entirely and start the next one from the best state.
            log(f"{name}: iter {it} regressed ({rank:.3f} < best {best[0]:.3f}), restarting from best")
            restore(f"Your last attempt scored rank {rank:.3f}, WORSE than your best ({best[0]:.3f}). It was "
                    "discarded and you are back at your best version above. Do not repeat that change: "
                    "make one different, targeted improvement and return the complete script.")
            continue

        fb = [{"type": "text", "text":
               "Your script ran. Comparison with the target (facts.json + views):\n" + res["feedback"]
               + f"\nBest rank so far: {best[0]:.3f} (rank = proxy score + small bonus for being closer)."
               "\n\nThe image shows the 6 axis-view silhouettes overlaid: GREY = both, RED = target "
               "material you are missing, BLUE = material you have that the target does not. GREEN grid lines "
               "are mm in the part frame (bbox min corner at 0, labelled on the edges; same frame as facts.json), "
               "so you can read off where each RED/BLUE region is. "
               "Fix the largest discrepancies first (volume, missing/extra regions, through-holes). "
               "Return the complete corrected script."}]
        if png_path.is_file():
            fb.append(_img(png_path, 1024))
        messages.append({"role": "user", "content": fb})
        _trim_images(messages)
        if improved:
            best_state = copy.deepcopy(messages)

    return best


_DROPPED_PARAMS = set()  # parameters the endpoint rejected once; never sent again


def _chat(client, messages, deadline, model=None):
    """One chat completion -> (text, finish_reason); retries without any sampling parameter the
    model rejects. finish_reason == "length" means the reply was cut off at max_tokens."""
    while True:
        kw = {"model": model or MODEL, "messages": messages, "max_tokens": MAX_TOKENS,
              "timeout": max(10, min(LLM_TIMEOUT_S, deadline - time.time() - 20))}
        if TEMPERATURE is not None:
            kw["temperature"] = TEMPERATURE
        for p in _DROPPED_PARAMS:
            kw.pop(p, None)
        try:
            resp = client.chat.completions.create(**kw)
            choice = resp.choices[0]
            return choice.message.content or "", getattr(choice, "finish_reason", None)
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            bad = [p for p in ("temperature", "max_tokens") if p in kw and p in msg
                   and ("deprecated" in msg or "unsupported" in msg or "not supported" in msg)]
            if not bad:
                raise
            _DROPPED_PARAMS.update(bad)


def _trim_images(messages, keep_last=1):
    """Keep the original views and only the latest overlay image, to bound the context size."""
    overlay_idx = [i for i, m in enumerate(messages[2:], start=2)
                   if m["role"] == "user" and isinstance(m["content"], list)
                   and any(c.get("type") == "image_url" for c in m["content"])]
    for i in overlay_idx[:-keep_last]:
        messages[i]["content"] = [c for c in messages[i]["content"] if c.get("type") != "image_url"]


def run_all(case_dirs, work_root, deadline, log=print, results=None):
    """Run every (case, chain) in parallel threads (LLM calls are I/O bound; CAD runs in
    subprocesses). `results` is filled as each chain finishes with the best (score, step) per
    case, so a caller can use partial results if it must stop waiting."""
    import threading
    work_root = Path(work_root)
    results = {} if results is None else results
    if not MODEL:
        log("OPENAI_MODEL not set: skipping the LLM coder")
        return results
    jobs = []  # (case, chain kind, variant number among chains of that kind)
    for c in case_dirs:
        seen = {}
        for chain in CHAINS:
            seen[chain] = seen.get(chain, 0) + 1
            jobs.append((Path(c), chain, seen[chain]))
    workers = int(os.environ.get("LLM_PARALLEL", str(max(1, len(jobs)))))
    log(f"LLM coder: {len(case_dirs)} cases x chains {CHAINS} = {len(jobs)} jobs, "
        f"{MAX_ITERS} iterations each, model {MODEL}"
        + (f", escalating to {ESCALATE_MODEL} when stuck below {ESCALATE_BELOW} "
           f"(max {ESCALATE_MAX}/chain)" if ESCALATE_MODEL and ESCALATE_MODEL != MODEL else ""))
    lock = threading.Lock()

    def on_done(name, chain):
        def cb(f):
            try:
                score, step = f.result()
            except Exception as e:  # noqa: BLE001
                log(f"{name}[{chain}]: chain crashed: {type(e).__name__}: {e}")
                return
            log(f"{name}[{chain}]: finished, best rank {score:.3f}")
            with lock:
                if step and score > results.get(name, (0.0, None))[0]:
                    results[name] = (score, step)
        return cb

    pool = ThreadPoolExecutor(max_workers=workers)
    futs = []
    for case, chain, variant in jobs:
        tag = f"{chain}{variant if variant > 1 else ''}"
        f = pool.submit(solve_case, case, work_root / case.name / tag, deadline, None, log, chain, variant)
        f.add_done_callback(on_done(case.name, tag))
        futs.append(f)
    try:  # poll so Ctrl+C reaches the main thread (it is swallowed while blocked on Windows)
        while not all(f.done() for f in futs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        log("Interrupted: stopping now")
        os._exit(130)
    pool.shutdown(wait=False)
    return results


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("usage: python llm_coder.py <inputs_dir> <outputs_dir> [test_case_N ...]")
    inputs, outputs = Path(sys.argv[1]), Path(sys.argv[2])
    only = set(sys.argv[3:])
    cases = sorted((p for p in inputs.glob("test_case_*") if (p / "description.md").is_file()
                    and (not only or p.name in only)),
                   key=lambda p: int(p.name.removeprefix("test_case_")))
    outputs.mkdir(parents=True, exist_ok=True)
    res = run_all(cases, outputs / "_llm_work", time.time() + 18 * 60)
    for name, (score, step) in sorted(res.items()):
        if step:
            shutil.copy(step, outputs / f"{name}.stp")
        print(f"{name}: {score:.3f} {'-> ' + str(step) if step else '(no valid build)'}")
