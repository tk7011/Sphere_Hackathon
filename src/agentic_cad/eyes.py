"""Stage 6: one VLM pass over reference | ours | diff panels of all views."""
import json
from pathlib import Path

from . import llm

SYSTEM = (Path(__file__).parent / "prompts" / "eyes.md").read_text(encoding="utf-8")


def inspect(checklist: dict, panels: dict, ious: dict, scores: dict, timeout: float) -> dict:
    parts = [f"# Checklist\n{json.dumps(checklist)}\n\n# Our proxy scores (1 = perfect)\n{json.dumps(scores)}\n\n# Views"]
    for view, img in panels.items():
        parts += [f"{view}: silhouette IoU {ious[view]:.2f}", llm.image(img, max_px=1536)]
    return llm.chat_json(SYSTEM, parts, timeout=timeout)


def is_ok(verdict: dict) -> bool:
    return bool(verdict.get("ok")) or not verdict.get("issues")


def as_feedback(verdict: dict) -> str:
    lines = [f"- [{i.get('view')}] {i.get('feature')}: {i.get('problem')} -> {i.get('fix')}"
             for i in verdict.get("issues", [])[:5] if isinstance(i, dict)]
    return ("Visual check against the reference views. Fix only these, keep everything else unchanged:\n"
            + "\n".join(lines))
