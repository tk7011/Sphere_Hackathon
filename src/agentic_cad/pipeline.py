"""Per-part orchestration: fallback -> feature sheet -> planner -> coder/validator (loop A) -> render/proxies/eyes (loop B) -> select."""
import json
import re
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw

from . import coder, config, eyes, eyes_grid, fallback, features, llm, planner, proxies, render, sandbox, select, validator
from .io import Case, load_cases


_OCC = threading.Lock()  # OpenCASCADE (STEP import, meshing) is not thread-safe; LLM calls and sandboxes run in parallel


# Staged build (STAGED=1): (name, instruction, start of the findings this stage can fix; () = all). The last entry repeats.
STAGES = [
    ("hull", "Build only the outer body, so that the bounding box and the outline in the six axis views match. "
             "Leave out holes, pockets, fillets and chamfers. The volume is too high at this stage; that is expected.",
     ("bounding box", "silhouette")),
    ("bores", "Keep the previous script unchanged and add every cylindrical hole, bore, shaft and boss listed under 'exact' in the checklist.",
     ("the solid has", "holes of")),
    ("cuts", "Keep the previous script unchanged and add the remaining pockets, slots and cut-outs.",
     ("volume", "bounding box", "silhouette")),
    ("edges", "Keep the previous script unchanged and add the fillets and chamfers.", ("volume",)),
    ("polish", "Revise the script to fix what the feedback lists.", ()),
]


def measured(rep, ious: dict, only: tuple) -> str:
    """Validator findings and silhouette overlaps as coder feedback, cut down to what a build stage can fix."""
    found = [p for p in rep.feedback.split("; ") if p]
    found += [f"silhouette overlap in {view} is {iou:.2f} (1.00 = same outline)" for view, iou in ious.items()]
    return "; ".join(p for p in found if not only or p.startswith(only)) or "nothing is off for this stage"


def input_masks(case: Case) -> dict:
    return {view: render.input_mask(path) for view, path in case.views.items() if view in render.VIEWS}


def evaluate(step: Path, case: Case, masks: dict):
    """Validator, render and proxies for one STEP file. `scores` is None unless it is one valid solid."""
    rep = validator.validate(step, case.facts)
    if not rep.solid_ok:
        return rep, None, {}, {}
    mesh = render.tessellate(rep.shape)
    shots = {view: render.render(mesh, view, case.bbox) for view in render.VIEWS}
    ious = {view: render.iou(shots[view][1], mask) for view, mask in masks.items()}
    scores = proxies.score(rep.bbox, rep.volume, rep.genus,
                           [ious[v] for v in render.AXIS_VIEWS if v in ious], case.facts)
    return rep, scores, shots, ious


class Part:
    """One test case. Creating it puts a valid .stp on disk; run() tries to beat it."""

    def __init__(self, case: Case, output_dir: Path):
        self.case = case
        self.eyes_cache = {}  # EYES=grid: reference views, described once
        self.out = output_dir / f"{case.name}.stp"
        self.dir = config.WORK_DIR / case.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.best, self.best_tag, self.scores = None, "fallback", {}
        self.model_best = None  # proxy total of the best solid the model built in this run
        self.model_dir = (Path(config.MODEL_OUT_DIR).expanduser() if config.MODEL_OUT_DIR
                          else output_dir.with_name(output_dir.name + "_model"))
        self.started = time.monotonic()
        self._fallback()
        self.seconds = time.monotonic() - self.started  # run_all adds the LLM stages

    def _fallback(self) -> None:
        box = self.dir / "fallback.stp"
        fallback.write_box(self.case.bbox, box)
        existing = self.out.is_file() and validator.load_solid(self.out)[0] is not None
        if not existing:
            select.save_if_better(box, 0.0, self.out, None)  # before anything that could fail
        if not self.case.complete:  # nothing to validate or score against
            return self.log("fallback", note="facts.json incomplete: LLM stages skipped")
        self.masks = input_masks(self.case)
        if existing:  # an earlier run's output stays unless something scores higher
            self.offer(self.out, "existing", save=False)
        if not self._lazy():  # the box only competes when the lazy coder produced nothing
            self.offer(box, "fallback")

    def _lazy(self) -> bool:
        """V0 lazy coder (visual hulls with and without facts holes, facts build, bbox): official 0.693 on its own.
        Every candidate is scored here, so the best one by our proxies is what the LLM stages must beat."""
        try:
            import lazy_coder  # scripts/ is on sys.path when run as python scripts/main.py
            case_dir = next(iter(self.case.views.values())).parent.parent
            found = lazy_coder.candidates(str(case_dir))
        except Exception as exc:
            self.log("lazy", ok=False, note=f"{type(exc).__name__}: {exc}")
            return False
        scored = False
        for i, (label, shape) in enumerate(found):
            step = self.dir / f"lazy{i}.stp"
            try:
                lazy_coder.export_step(shape, str(step))
                scored |= self.offer(step, f"lazy:{label}")[1] is not None
            except Exception as exc:  # one bad candidate must not cost the others
                self.log("lazy", ok=False, note=f"{label}: {type(exc).__name__}: {exc}")
        return scored

    def log(self, stage: str, **data) -> None:
        event = {"t": round(time.monotonic() - self.started, 1), "stage": stage, **data}
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, default=str) + "\n")
        short = {k: v for k, v in data.items() if k in ("tag", "total", "saved", "ok", "note")}
        print(f"  [{self.case.name}] {stage} {short}", flush=True)

    def offer(self, step: Path, tag: str, save: bool = True):
        """Score a candidate; it replaces the output only with a higher proxy total."""
        with _OCC:
            rep, scores, shots, ious = evaluate(step, self.case, self.masks)
        if scores is None:
            saved = False
        elif not save:
            saved = True  # the file already is the output
        else:
            saved = select.save_if_better(step, scores["total"], self.out, self.best)
        if saved:
            self.best, self.best_tag, self.scores = scores["total"], tag, scores
        self.log("candidate", tag=tag, ok=rep.ok, saved=saved, total=scores and scores["total"],
                 scores=scores, feedback=rep.feedback)
        return rep, scores, shots, ious

    def keep_model(self, step: Path, scores: dict | None, shots: dict) -> None:
        """Copy the model's best solid so far, its script and a picture to the model folder: the output may be another solid."""
        if scores is None or (self.model_best is not None and scores["total"] <= self.model_best):
            return
        self.model_best = scores["total"]
        try:
            try:
                self.model_dir.mkdir(parents=True, exist_ok=True)
            except OSError:  # e.g. the container may only write to the output dir and /tmp
                self.model_dir = config.WORK_DIR / "model"
                self.model_dir.mkdir(parents=True, exist_ok=True)
            kept = self.model_dir / f"{self.case.name}.stp"
            shutil.copyfile(step, kept)
            shutil.copyfile(step.with_suffix(".py"), kept.with_suffix(".py"))
            panels = {view: render.panel(path, *shots[view]) for view, path in self.case.views.items() if view in shots}
            height, strip = next(iter(panels.values())).height, 30  # a label strip above each row, clear of the part
            sheet = Image.new("RGB", (3 * height, len(panels) * (height + strip)), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (view, p) in enumerate(panels.items()):
                sheet.paste(p, (0, i * (height + strip) + strip))
                draw.text((8, i * (height + strip) + 6), f"{view}: reference | model ({step.stem}, total {scores['total']:.3f}) | "
                          "difference (red = missing, blue = extra)", fill="black", font_size=18)
            sheet.save(kept.with_suffix(".png"))
        except Exception as exc:  # an extra to look at: it never costs the part
            self.log("error", note=f"model output: {type(exc).__name__}: {exc}")

    def run(self, deadline: float) -> None:
        def left() -> float:
            return deadline - time.monotonic()

        for folder in (self.model_dir, config.WORK_DIR / "model"):  # an earlier run's model output would mislead
            for stale in folder.glob(f"{self.case.name}.*") if folder.is_dir() else ():
                stale.unlink(missing_ok=True)
        if left() < config.MIN_STEP_S:
            return self.log("time guard", note="no time left for this part")
        try:
            sheet = features.read(self.case)
        except Exception as exc:  # facts in a form we have not seen: the model gets facts.json as it is
            self.log("error", note=f"features: {type(exc).__name__}: {exc}")
            sheet = {"exact": self.case.facts, "measured": {}}
        try:
            checklist = planner.plan(self.case, sheet, left())
        except Exception as exc:  # the coder still gets brief and feature sheet
            self.log("error", note=f"planner: {type(exc).__name__}: {exc}")
            checklist = {"targets": self.case.targets, "exact": sheet["exact"]}
        self.log("planner", checklist=checklist, measured=sheet["measured"])
        if config.STAGED:
            return self._staged(sheet, checklist, left)
        tried, totals = set(), set()  # scripts and proxy totals this part has seen: a repeat means the coder is stuck
        for c in range(config.CODER_MAX_CHAINS):
            if left() < config.MIN_STEP_S:
                return self.log("time guard", note="part deadline reached")
            if self._chain(c, sheet, checklist, left, tried, totals):
                return

    def _chain(self, c: int, sheet: dict, checklist: dict, left, tried: set, totals: set) -> bool:
        """One attempt from scratch, refined in loops A and B. False = stuck or rounds used up: a new chain may start."""
        temperature = 0.2 if c == 0 else 0.8  # later chains must not repeat chain 0
        code = feedback = None
        for b in range(config.MAX_EYES_ROUNDS + 1):
            good = None  # last attempt of this round that is one valid solid
            for a in range(config.MAX_CODER_ROUNDS):  # loop A: crash / params off
                if left() < config.MIN_STEP_S:
                    return False  # run() logs the time guard
                tag = f"c{c}b{b}a{a}"
                try:
                    code = coder.write(self.case, sheet, checklist, code, feedback, left(), temperature=temperature)
                except Exception as exc:  # e.g. thinking used up MAX_TOKENS: counts as a failed try
                    self.log("coder", tag=tag, ok=False, note=f"{type(exc).__name__}: {exc}")
                    continue
                key = "".join(re.sub(r"#.*", "", code).split())  # the script without comments and whitespace
                if key in tried:
                    self.log("coder", tag=tag, ok=False, note="stuck: the same script as an earlier try")
                    return False
                tried.add(key)
                step, error = sandbox.run_script(code, self.dir, tag, min(config.SCRIPT_TIMEOUT_S, max(left(), 1)))
                if error:
                    feedback = "The script failed:\n" + error
                    self.log("coder", tag=tag, ok=False, feedback=feedback)
                    continue
                rep, scores, shots, ious = self.offer(step, tag)
                self.keep_model(step, scores, shots)
                if scores and not rep.ok:
                    total = round(scores["total"], 4)
                    if total in totals:
                        self.log("coder", tag=tag, ok=False, note="stuck: the same score as an earlier try")
                        return False
                    totals.add(total)
                feedback = "The validator measured the solid: " + rep.feedback
                if scores:
                    good = (tag, code, rep, scores, shots, ious)
                if rep.ok:
                    break
            if good is None or b == config.MAX_EYES_ROUNDS or left() < config.MIN_STEP_S:
                return False
            tag, code, rep, scores, shots, ious = good
            panels = {v: render.panel(p, *shots[v]) for v, p in self.case.views.items() if v in shots}
            for view, img in panels.items():
                img.save(self.dir / f"{tag}_{view}.png")
            try:
                verdict = (eyes_grid.inspect(self.case, shots, left(), cache=self.eyes_cache) if config.EYES == "grid" else eyes.inspect(checklist, panels, ious, scores, left()))  # loop B: visual issues
            except Exception as exc:  # no visual feedback this round; the validator's still counts
                self.log("error", note=f"eyes: {type(exc).__name__}: {exc}")
                verdict = {"ok": False, "issues": []}
            looks_ok = (eyes_grid if config.EYES == "grid" else eyes).is_ok(verdict)
            self.log("eyes", tag=tag, ok=looks_ok, verdict=verdict)
            if looks_ok and rep.ok:
                return True
            feedback = "\n".join(([] if rep.ok else ["The validator measured the solid: " + rep.feedback])
                                 + ([] if looks_ok else [(eyes_grid if config.EYES == "grid" else eyes).as_feedback(verdict)]))
        return False

    def _staged(self, sheet: dict, checklist: dict, left) -> None:
        """Hull first, then one feature group per stage. A stage starts from the best script so far and gets two tries."""
        base = None  # (code, rep, ious, total) of the best script; the output file may still be the lazy solid
        again = None  # (code, feedback) for the second try at a stage, after a script that failed or scored no better
        stage = tries = 0
        for i in range(config.MAX_STAGE_ROUNDS):
            if left() < config.MIN_STEP_S:
                return self.log("time guard", note="part deadline reached")
            name, instruction, only = STAGES[min(stage, len(STAGES) - 1)]
            tag = f"s{i}{name}"
            if again:
                prev, feedback = again
            elif base:
                prev, feedback = base[0], "The validator measured the solid: " + measured(base[1], base[2], only)
            else:
                prev = feedback = None
            again, better = None, False
            try:
                code = coder.write(self.case, sheet, checklist, prev, feedback, left(), f"{name}. {instruction}")
            except Exception as exc:  # e.g. thinking used up MAX_TOKENS: a failed try, the next one asks the same again
                self.log("coder", tag=tag, ok=False, note=f"{type(exc).__name__}: {exc}")
            else:
                step, error = sandbox.run_script(code, self.dir, tag, min(config.SCRIPT_TIMEOUT_S, max(left(), 1)))
                if error:
                    self.log("coder", tag=tag, ok=False, feedback=error)
                    again = (code, "The script failed:\n" + error)
                else:
                    rep, scores, shots, ious = self.offer(step, tag)
                    self.keep_model(step, scores, shots)
                    if rep.ok:
                        return
                    if scores is None:  # not one valid solid
                        again = (code, "The validator measured the solid: " + rep.feedback)
                    elif base is None or scores["total"] > base[3]:
                        base, better = (code, rep, ious, scores["total"]), True
                    else:
                        again = (base[0], "A try at this stage measured: " + measured(rep, ious, only)
                                 + "\nThat is not better than the previous script. Try this stage again from it.")
            if better or tries:  # improved, or the second try is used up: next stage, from the best script
                stage, tries, again = stage + 1, 0, None
            else:
                tries = 1


def print_table(rows: list[dict]) -> None:
    cols = ["total", "volume", "surface", "dimensions", "holes"]
    print(f"\n{'part':<14}{'best':<10}" + "".join(f"{c:>11}" for c in cols) + f"{'seconds':>9}{'model':>8}")
    for r in rows:
        model = r.get("model")  # the model's best total in this run, whatever became the output
        print(f"{r['part']:<14}{r['best']:<10}" + "".join(f"{r.get(c, 0):>11.3f}" for c in cols) + f"{r['seconds']:>9.1f}"
              + (f"{model:>8.3f}" if model is not None else ""))
    if rows:
        print(f"{'mean':<24}{sum(r.get('total', 0) for r in rows) / len(rows):>11.3f}   (own proxies, not the hidden scorer)")


def _run(part: Part, deadline: float) -> None:
    now = time.monotonic()
    try:
        part.run(deadline)
    except Exception as exc:  # the best .stp so far is already on disk
        part.log("error", note=f"{type(exc).__name__}: {exc}")
    part.seconds += time.monotonic() - now


def run_all(input_dir: Path, output_dir: Path) -> list[dict]:
    budget_end = time.monotonic() + config.TIME_BUDGET_S * 0.95  # 5 % global reserve
    output_dir.mkdir(parents=True, exist_ok=True)
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for case in load_cases(input_dir):  # every part gets its fallback before any slow work starts
        try:
            parts.append(Part(case, output_dir))
        except Exception:
            traceback.print_exc()

    if not llm.available():
        print("OPENAI_BASE_URL / OPENAI_MODEL not set: fallback boxes only")
    todo = [p for p in parts if llm.available() and p.case.complete]
    # all parts side by side, each until budget_end: vLLM batches their requests at almost the same speed per request
    with ThreadPoolExecutor(max_workers=max(1, len(todo))) as pool:
        list(pool.map(lambda part: _run(part, budget_end), todo))

    rows = [{"part": p.case.name, "best": p.best_tag, **p.scores, "seconds": p.seconds, "model": p.model_best} for p in parts]
    (config.WORK_DIR / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print_table(rows)
    return rows
