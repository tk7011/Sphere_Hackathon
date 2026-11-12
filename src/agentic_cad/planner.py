"""Stage 1: one VLM call that turns brief, feature sheet and views into a JSON feature checklist."""
import json
from pathlib import Path

from . import llm
from .io import Case

SYSTEM = (Path(__file__).parent / "prompts" / "planner.md").read_text(encoding="utf-8")


def plan(case: Case, sheet: dict, timeout: float) -> dict:
    parts = [f"# Design brief\n{case.description}\n\n# Feature sheet\n{json.dumps(sheet)}\n\n# Views"]
    for name, path in case.views.items():
        parts += [name, llm.image(path)]
    if case.context:
        parts += ["context.png: the part highlighted in orange inside its assembly", llm.image(case.context)]
    checklist = llm.chat_json(SYSTEM, parts, timeout=timeout)
    checklist["targets"] = case.targets  # numbers are copied from facts.json, never taken from the model
    checklist["exact"] = sheet["exact"]  # so are the holes, shafts and bosses
    return checklist
