"""The whole chain on practice part 3, with the VLM replaced by canned replies, plus the sandbox."""
import json
import runpy
import shutil
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_cad import coder, config, features, llm, pipeline, sandbox, validator
from conftest import BUSHING_SCRIPT, INPUTS


@pytest.fixture
def one_case(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "MODEL_OUT_DIR", tmp_path / "model")
    (tmp_path / "work").mkdir()
    shutil.copytree(INPUTS / "test_case_3", tmp_path / "in" / "test_case_3")
    return tmp_path / "in", tmp_path / "out"


def fake_vlm(monkeypatch, coder_replies, eyes_replies):
    calls = []
    fake_vlm.coder_temperatures = []

    def chat(system, parts, *, timeout, temperature=0.2, thinking=False):
        stage = "planner" if "CAD planner" in system else "coder" if "CadQuery code" in system else "eyes"
        calls.append((stage, parts))
        if stage == "coder":
            fake_vlm.coder_temperatures.append(temperature)
        if stage == "planner":
            return 'Here is the plan: {"name": "bushing", "features": [], "targets": {"volume_mm3": 1}}'
        if stage == "coder":
            return "```python\n" + coder_replies.pop(0) + "```"
        return json.dumps(eyes_replies.pop(0))

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(llm, "available", lambda: True)
    return calls


def text_parts(parts: list) -> list:
    """A coder call without its views: checklist, then previous script with feedback, then the build stage."""
    return [p for p in parts if isinstance(p, str) and p.startswith("# ") and not p.startswith("# Views")]


def log(work: Path) -> list[dict]:
    return [json.loads(line) for line in (work / "test_case_3" / "log.jsonl").read_text().splitlines()]


def test_without_llm_every_part_gets_a_valid_fallback(one_case, monkeypatch):
    monkeypatch.setattr(llm, "available", lambda: False)
    rows = pipeline.run_all(*one_case)
    assert [r["best"] for r in rows] == ["fallback"]
    assert validator.load_solid(one_case[1] / "test_case_3.stp")[0] is not None


def test_every_lazy_candidate_is_scored_by_the_pipeline(one_case, monkeypatch):
    """The lazy coder's own pick left a better candidate behind on parts 7 and 8: the pipeline's proxies choose now."""
    import cadquery as cq
    from conftest import bushing

    def export_step(shape, path):
        if shape is None:
            raise ValueError("no export")
        cq.exporters.export(shape, path, exportType="STEP")

    lazy = SimpleNamespace(export_step=export_step, candidates=lambda case_dir: [
        ("small", bushing(100.0)), ("broken", None), ("right", bushing()), ("box", bushing(90.0))])
    monkeypatch.setitem(sys.modules, "lazy_coder", lazy)
    monkeypatch.setattr(llm, "available", lambda: False)
    rows = pipeline.run_all(*one_case)

    assert rows[0]["best"] == "lazy:right" and rows[0]["total"] > 0.97, rows
    events = log(config.WORK_DIR)
    assert [e["tag"] for e in events if e["stage"] == "candidate"] == ["lazy:small", "lazy:right", "lazy:box"]  # no fallback box
    assert [e["note"] for e in events if e["stage"] == "lazy"] == ["broken: ValueError: no export"]
    assert validator.validate(one_case[1] / "test_case_3.stp", json.loads(
        (INPUTS / "test_case_3" / "facts.json").read_text())).ok


def test_loops_a_and_b_end_in_the_correct_part(one_case, monkeypatch):
    good, too_small = BUSHING_SCRIPT.replace("OUTER", "127.0"), BUSHING_SCRIPT.replace("OUTER", "100.0")
    no_flange = good.replace("sleeve.union(flange)", "sleeve")
    calls = fake_vlm(
        monkeypatch,
        coder_replies=["import cadquery as cq\nresult = cq.Workplane().box(1, 1, 1).fillet(9)\n",  # crashes
                       too_small,  # valid solid, validator: volume off
                       no_flange,  # still off -> loop A used up, eyes look at it
                       good],
        eyes_replies=[{"ok": False, "issues": [{"view": "view_0_front", "feature": "flange", "problem": "missing",
                                                "fix": "add the flange d132.08 x 2.54 at the +X end"}]},
                      {"ok": True, "issues": []}],
    )
    rows = pipeline.run_all(*one_case)

    assert rows[0]["best"] == "c0b1a0" and rows[0]["total"] > 0.97, rows
    assert validator.validate(one_case[1] / "test_case_3.stp", json.loads(
        (INPUTS / "test_case_3" / "facts.json").read_text())).ok
    events = [e for e in log(config.WORK_DIR) if e["stage"] != "lazy"]  # lazy_coder lives in scripts/, not importable here
    assert [e["stage"] for e in events] == ["candidate", "planner", "coder", "candidate", "candidate", "eyes",
                                            "candidate", "eyes"]
    assert events[1]["checklist"]["targets"]["volume_mm3"] == 177662.6  # copied from facts.json, not the model
    assert events[1]["checklist"]["exact"]["cylindrical_holes_and_bores"][0]["id"] == "H1"  # the sheet, written by code
    planner_call = [parts for stage, parts in calls if stage == "planner"][0]
    assert "# Feature sheet" in planner_call[0] and '"seen_through": "view_3_right"' in planner_call[0]
    seen = [parts for stage, parts in calls if stage == "coder"]
    assert all(sum(isinstance(p, dict) for p in parts) == 8 for parts in seen)  # the 8 views, on every attempt
    assert seen[0][0].startswith("# Views") and seen[0][1] == "view_0_front"  # before the text: same prefix on a retry
    coder_calls = [text_parts(parts) for parts in seen]
    assert len(coder_calls[0]) == 1  # first attempt: no previous script
    assert '"id": "H1"' in coder_calls[0][0] and "facts.json" not in coder_calls[0][0]
    assert "# Measured from the views" in coder_calls[0][0] and '"revolved_about": "X"' in coder_calls[0][0]
    assert "The script failed" in coder_calls[1][1]
    assert "volume is" in coder_calls[2][1] and "must be 177662.60" in coder_calls[2][1]
    assert "add the flange" in coder_calls[3][1] and no_flange in coder_calls[3][1]
    eyes_call = [parts for stage, parts in calls if stage == "eyes"][0]
    assert sum(isinstance(p, dict) for p in eyes_call) == 8  # one panel per view


def test_staged_build_retries_a_stage_from_the_best_script(one_case, monkeypatch):
    monkeypatch.setattr(config, "STAGED", True)
    monkeypatch.setattr(config, "CODER_IMAGES", False, raising=False)
    good, too_small = BUSHING_SCRIPT.replace("OUTER", "127.0"), BUSHING_SCRIPT.replace("OUTER", "100.0")
    no_flange = good.replace("sleeve.union(flange)", "sleeve")
    calls = fake_vlm(monkeypatch, eyes_replies=[], coder_replies=[
        "import cadquery as cq\nresult = cq.Workplane().box(1, 1, 1).fillet(9)\n",  # hull: crashes
        no_flange,  # hull, second try: valid, becomes the script to build on
        too_small,  # bores: valid but scores lower
        good])  # bores, second try: matches facts.json, done
    rows = pipeline.run_all(*one_case)

    assert rows[0]["best"] == "s3bores" and rows[0]["total"] > 0.97, rows
    events = [e for e in log(config.WORK_DIR) if e["stage"] not in ("lazy", "planner")]
    assert [e.get("tag") for e in events] == ["fallback", "s0hull", "s1hull", "s2bores", "s3bores"]
    hull, hull2, bores, bores2 = [parts for stage, parts in calls if stage == "coder"]
    assert all(isinstance(p, str) for p in hull)  # CODER_IMAGES=0: text only
    assert len(hull) == 2 and hull[1].startswith("# Build stage: hull.")
    assert "The script failed" in hull2[1]
    assert no_flange in bores[1] and bores[2].startswith("# Build stage: bores.")
    assert "volume is" not in bores[1]  # the bores stage sees hole findings only
    assert no_flange in bores2[1] and too_small not in bores2[1] and "not better than the previous script" in bores2[1]


def test_a_worse_candidate_never_replaces_the_output(one_case, monkeypatch):
    good = BUSHING_SCRIPT.replace("OUTER", "127.0")
    fake_vlm(monkeypatch, coder_replies=[good], eyes_replies=[{"ok": True}])
    pipeline.run_all(*one_case)
    best = (one_case[1] / "test_case_3.stp").read_bytes()

    monkeypatch.setattr(config, "MAX_EYES_ROUNDS", 0)
    fake_vlm(monkeypatch, coder_replies=[BUSHING_SCRIPT.replace("OUTER", "100.0")] * 3, eyes_replies=[])
    rows = pipeline.run_all(*one_case)
    assert rows[0]["best"] == "existing"
    assert (one_case[1] / "test_case_3.stp").read_bytes() == best


def test_the_models_best_solid_is_kept_apart_from_the_output(one_case, monkeypatch, capsys):
    """When the lazy or an earlier solid wins, the output says nothing about what the model built."""
    from PIL import Image
    good, small, smaller = (BUSHING_SCRIPT.replace("OUTER", d) for d in ("127.0", "100.0", "95.0"))
    fake_vlm(monkeypatch, coder_replies=[good], eyes_replies=[{"ok": True}])
    pipeline.run_all(*one_case)
    kept = config.MODEL_OUT_DIR / "test_case_3.py"
    assert kept.read_text() == good

    monkeypatch.setattr(config, "MAX_EYES_ROUNDS", 0)
    monkeypatch.setattr(config, "CODER_MAX_CHAINS", 1)
    fake_vlm(monkeypatch, coder_replies=[small, smaller], eyes_replies=[])
    rows = pipeline.run_all(*one_case)
    assert rows[0]["best"] == "existing"
    assert kept.read_text() == small  # this run's best model script, not its last and not the earlier run's
    solid, why = validator.load_solid(kept.with_suffix(".stp"))
    assert solid is not None and solid.Volume() < 0.9 * 177662.6, why
    assert Image.open(kept.with_suffix(".png")).size == (3 * 512, 8 * (512 + 30))  # per view a label strip, then reference | model | difference
    totals = [e["total"] for e in log(config.WORK_DIR) if e["stage"] == "candidate" and e["tag"].startswith("c0")]
    assert rows[0]["model"] == totals[-2] and rows[0]["model"] < rows[0]["total"]
    assert f"{rows[0]['model']:.3f}" in capsys.readouterr().out.splitlines()[-2]  # the table shows it per part

    fake_vlm(monkeypatch, coder_replies=["import cadquery as cq\nresult = 1 / 0\n"], eyes_replies=[])
    rows = pipeline.run_all(*one_case)
    assert rows[0]["model"] is None and not list(config.MODEL_OUT_DIR.glob("test_case_3.*"))  # nothing stale is left


def test_model_folder_is_beside_the_output_dir_or_under_tmp(one_case, monkeypatch):
    """Without MODEL_OUT_DIR the folder is "<output dir>_model": on Jupyter that is visible next to the run's outputs."""
    monkeypatch.setattr(config, "MODEL_OUT_DIR", "")
    monkeypatch.setattr(config, "MAX_EYES_ROUNDS", 0)
    monkeypatch.setattr(config, "CODER_MAX_CHAINS", 1)
    small = BUSHING_SCRIPT.replace("OUTER", "100.0")
    fake_vlm(monkeypatch, coder_replies=[small], eyes_replies=[])
    pipeline.run_all(*one_case)
    beside = one_case[1].with_name("out_model")
    assert sorted(p.name for p in beside.iterdir()) == ["test_case_3.png", "test_case_3.py", "test_case_3.stp"]
    assert [p.name for p in one_case[1].iterdir()] == ["test_case_3.stp"]  # the output dir holds the solids only

    shutil.rmtree(beside)
    beside.write_text("in the way")  # stands for a parent the container may not write to
    fake_vlm(monkeypatch, coder_replies=[small], eyes_replies=[])
    pipeline.run_all(*one_case)
    assert (config.WORK_DIR / "model" / "test_case_3.py").read_text() == small


def test_a_repeated_script_or_score_ends_the_chain_and_a_fresh_one_starts(one_case, monkeypatch):
    """Real runs: 7 byte-identical scripts for one part, the same score 6 to 9 times for others."""
    monkeypatch.setattr(config, "CODER_MAX_CHAINS", 3)
    good, too_small = BUSHING_SCRIPT.replace("OUTER", "127.0"), BUSHING_SCRIPT.replace("OUTER", "100.0")
    calls = fake_vlm(monkeypatch, eyes_replies=[{"ok": True}], coder_replies=[
        too_small,  # chain 0: valid, volume off
        too_small + "  # try again\n",  # the same script but for a comment: stuck, chain 0 ends
        too_small + "x = 1\n",  # chain 1: another script with the same score: stuck, chain 1 ends
        good])  # chain 2
    rows = pipeline.run_all(*one_case)

    assert rows[0]["best"] == "c2b0a0" and rows[0]["total"] > 0.97, rows
    assert fake_vlm.coder_temperatures == [0.2, 0.2, 0.8, 0.8]  # later chains spread out
    first, retry, fresh1, fresh2 = [text_parts(parts) for stage, parts in calls if stage == "coder"]
    assert len(first) == 1 and "volume is" in retry[1]  # a chain refines as before
    assert len(fresh1) == 1 and len(fresh2) == 1  # a new chain starts without a previous script
    stuck = [(e["tag"], e["note"]) for e in log(config.WORK_DIR) if "stuck" in e.get("note", "")]
    assert [tag for tag, _ in stuck] == ["c0b0a1", "c1b0a0"], stuck
    assert [e["stage"] for e in log(config.WORK_DIR)].count("eyes") == 1  # a stuck chain does not go to the eyes


def test_chains_stop_at_the_limit(one_case, monkeypatch):
    monkeypatch.setattr(config, "CODER_MAX_CHAINS", 2)
    monkeypatch.setattr(config, "MAX_EYES_ROUNDS", 0)  # a chain is loop A only: three tries
    scripts = [BUSHING_SCRIPT.replace("OUTER", f"{d}.0") for d in (100, 101, 102, 103, 104, 105, 106)]
    fake_vlm(monkeypatch, coder_replies=list(scripts), eyes_replies=[])  # 7 different scripts, all off
    pipeline.run_all(*one_case)
    tags = [e["tag"] for e in log(config.WORK_DIR) if e["stage"] == "candidate" and e["tag"].startswith("c")]
    assert tags == ["c0b0a0", "c0b0a1", "c0b0a2", "c1b0a0", "c1b0a1", "c1b0a2"], tags


def test_parts_run_side_by_side(one_case, monkeypatch):
    shutil.copytree(one_case[0] / "test_case_3", one_case[0] / "test_case_30")
    both_planning = threading.Barrier(2, timeout=60)  # breaks unless both parts plan at the same time
    good = BUSHING_SCRIPT.replace("OUTER", "127.0")

    def chat(system, parts, *, timeout, temperature=0.2, thinking=False):
        if "CAD planner" in system:
            both_planning.wait()
            return '{"features": []}'
        return "```python\n" + good + "```" if "CadQuery code" in system else '{"ok": true}'

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(llm, "available", lambda: True)
    rows = pipeline.run_all(*one_case)
    assert [r["best"] for r in rows] == ["c0b0a0", "c0b0a0"], rows


def test_failed_planner_coder_and_eyes_replies_do_not_end_the_part(one_case, monkeypatch):
    good = BUSHING_SCRIPT.replace("OUTER", "127.0")

    coder_replies = [ValueError("empty reply (finish_reason=length)"), good]

    def chat(system, parts, *, timeout, temperature=0.2, thinking=False):
        if "CadQuery code" in system and "CAD planner" not in system:
            reply = coder_replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return "```python\n" + reply + "```"
        return "Let me think about the views first..."  # planner, eyes and the repair retry: no JSON

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(llm, "available", lambda: True)
    rows = pipeline.run_all(*one_case)
    assert rows[0]["best"] == "c0b0a1", rows  # b0a0 was the cut-off reply
    notes = [e["note"] for e in log(config.WORK_DIR) if e["stage"] == "error"]
    assert [n.split(":")[0] for n in notes] == ["planner", "eyes"], notes
    plan = next(e for e in log(config.WORK_DIR) if e["stage"] == "planner")["checklist"]
    assert plan["exact"]["coaxial"][0]["axis"] == "X"  # without a plan the coder still gets the sheet


def test_unreadable_features_fall_back_to_the_raw_facts(one_case, monkeypatch):
    monkeypatch.setattr(features, "read", lambda case: 1 / 0)
    calls = fake_vlm(monkeypatch, coder_replies=[BUSHING_SCRIPT.replace("OUTER", "127.0")], eyes_replies=[{"ok": True}])
    rows = pipeline.run_all(*one_case)
    assert rows[0]["best"] == "c0b0a0", rows
    assert '"centres": [[10.8, 66.04, 66.04]]' in calls[0][1][0]  # the planner got facts.json as it is


def test_llm_failure_keeps_the_fallback(one_case, monkeypatch):
    def down(*args, **kwargs):
        raise ConnectionError("endpoint down")

    monkeypatch.setattr(llm, "chat", down)
    monkeypatch.setattr(llm, "available", lambda: True)
    rows = pipeline.run_all(*one_case)
    assert rows[0]["best"] == "fallback" and (one_case[1] / "test_case_3.stp").is_file()


def test_part_deadline_stops_the_loops(one_case, monkeypatch):
    monkeypatch.setattr(config, "TIME_BUDGET_S", 1.0)  # less than MIN_STEP_S per part
    calls = fake_vlm(monkeypatch, coder_replies=[], eyes_replies=[])
    rows = pipeline.run_all(*one_case)
    assert rows[0]["best"] == "fallback" and calls == []


def fake_client(content, reasoning, finish_reason="stop"):
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    reply = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: reply)))


def test_answer_filed_under_reasoning_is_used_only_without_thinking(monkeypatch):
    monkeypatch.setattr(llm, "_client", fake_client("", '{"ok": true}'))
    assert llm.chat("s", ["p"], timeout=5) == '{"ok": true}'
    monkeypatch.setattr(llm, "_client", fake_client(None, "long thoughts", "length"))
    with pytest.raises(ValueError, match=r"finish_reason=length, 13 chars of reasoning"):
        llm.chat("s", ["p"], timeout=5, thinking=True)


def test_json_failure_shows_the_reply(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: "I cannot see the part")
    with pytest.raises(ValueError, match="I cannot see the part"):
        llm.chat_json("s", ["p"], timeout=5)


def test_debug_planner_prints_the_raw_reply(monkeypatch, capsys):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: 'Plan: {"features": []}')
    monkeypatch.setattr(sys, "argv", ["debug_planner.py", str(INPUTS / "test_case_3")])
    runpy.run_path(str(Path(__file__).parents[1] / "tools" / "debug_planner.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert 'Plan: {"features": []}' in out and '"volume_mm3": 177662.6' in out


def test_json_repair_retry(monkeypatch):
    replies = ["not json at all", '<think>hm</think>{"ok": true}']
    monkeypatch.setattr(llm, "chat", lambda *a, **k: replies.pop(0))
    assert llm.chat_json("s", ["p"], timeout=5) == {"ok": True}


@pytest.mark.parametrize("example", sorted((Path(coder.__file__).parent / "examples").glob("*.py")), ids=lambda p: p.stem)
def test_examples_build_one_valid_solid(example, tmp_path):
    step, error = sandbox.run_script(example.read_text(), tmp_path, example.stem)
    assert not error, error
    assert validator.load_solid(step)[0] is not None


def test_sandbox_exports_one_solid(tmp_path):
    """Real runs lost parts 1, 5 and 7 to "the result has N solids": touching bodies are fused, a floating one is dropped."""
    def volume(name: str, result: str) -> float:
        step, error = sandbox.run_script(f"import cadquery as cq\nresult = {result}\n", tmp_path, name)
        assert not error, error
        solid, why = validator.load_solid(step)
        assert solid is not None, why
        return solid.Volume()

    box = 'cq.Workplane("XY").box(10, 10, 10, centered=False)'
    assert volume("overlap", f"{box}.add({box}.translate((5, 0, 0)))") == pytest.approx(1500)
    assert volume("apart", f'{box}.add(cq.Workplane("XY").box(2, 2, 2).translate((50, 0, 0)))') == pytest.approx(1000)
    assert volume("single", box) == pytest.approx(1000)


def test_sandbox_reports_errors_and_timeouts(tmp_path):
    assert "ZeroDivisionError" in sandbox.run_script("1 / 0\n", tmp_path, "crash")[1]
    assert "named `result`" in sandbox.run_script("x = 1\n", tmp_path, "noresult")[1]
    assert "timed out" in sandbox.run_script("while True:\n    pass\n", tmp_path, "loop", timeout=3)[1]


def test_case_without_facts_still_gets_a_box(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    case_dir = tmp_path / "in" / "test_case_1"
    case_dir.mkdir(parents=True)
    (case_dir / "description.md").write_text("**Envelope:** 19.0 x 19.0 x 50.8 mm (X x Y x Z)")
    (case_dir / "facts.json").write_text("{broken")
    pipeline.run_all(tmp_path / "in", tmp_path / "out")
    solid, _ = validator.load_solid(tmp_path / "out" / "test_case_1.stp")
    assert round(solid.BoundingBox().zlen, 1) == 50.8


@pytest.mark.parametrize("axis", "XYZ")
def test_revolve_recipes_of_the_coder_prompt_build_in_the_part_frame(axis):
    """A real run gave revolve() a point and a direction in part coordinates and got a fragment: coder.md spells the call out."""
    import re

    import cadquery as cq
    line = next(text for text in coder.SYSTEM.splitlines() if f"about {axis}," in text and ".revolve(" in text)
    recipe = re.search(r"`(cq\.Workplane[^`]*)`", line).group(1)
    pts = [(0, 5), (0, 20), (10, 20), (10, 5)]  # (position along the axis, radius): a ring 10 long, d40, bore d10
    box = eval(recipe, {"cq": cq, "pts": pts, "cx": 20.0, "cy": 20.0, "cz": 20.0}).val().BoundingBox()
    assert (box.xmin, box.ymin, box.zmin) == pytest.approx((0, 0, 0), abs=1e-6)
    assert (box.xlen, box.ylen, box.zlen) == pytest.approx([10 if a == axis else 40 for a in "XYZ"])


def test_cyl_helpers_span_exactly():
    from agentic_cad.helpers import cyl, cyl_ends
    for axis, i in (("X", 0), ("Y", 1), ("Z", 2)):  # "Y" is the case where an "XZ" extrude would go to -Y
        bb = cyl([10, 20, 30], axis, [2.0, 14.0], 6.0).val().BoundingBox()
        assert ((bb.xmin, bb.ymin, bb.zmin)[i], (bb.xmax, bb.ymax, bb.zmax)[i]) == pytest.approx((2.0, 14.0))
        assert bb.center.toTuple()[(i + 1) % 3] == pytest.approx([10, 20, 30][(i + 1) % 3])
    slanted = cyl_ends([0, 0, 0], [10, 10, 0], 4.0).val()
    assert slanted.Volume() == pytest.approx(3.14159265 * 4 * 200 ** 0.5, rel=1e-6)
