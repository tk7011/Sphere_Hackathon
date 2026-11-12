"""Stage 2: the VLM writes one CadQuery script that assigns the solid to `result`."""
import json
import re
from pathlib import Path

from . import config, llm
from .io import Case

_HERE = Path(__file__).parent
SYSTEM = (_HERE / "prompts" / "coder.md").read_text(encoding="utf-8") + (
    "\n\n## Predefined helpers (already defined in your script, do not redefine)\n```python\n"
    + (_HERE / "helpers.py").read_text(encoding="utf-8").split("\n", 2)[2].strip() + "\n```") + "".join(
    f"\n\n## Example: {p.stem}\n```python\n{p.read_text(encoding='utf-8')}```"
    for p in sorted((_HERE / "examples").glob("*.py")))


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return (max(blocks, key=len) if blocks else text).strip() + "\n"


def write(case: Case, sheet: dict, checklist: dict, prev_code: str | None, feedback: str | None, timeout: float,
          stage: str | None = None, temperature: float = 0.2) -> str:
    # facts.json reaches the coder as checklist["exact"], see planner.plan
    parts = []
    if config.CODER_IMAGES and case.views:  # before the text: every retry for a part then starts with the same prefix
        parts.append("# Views of the original part")
        for name, path in case.views.items():
            parts += [name, llm.image(path)]
    parts.append(f"# Checklist\n{json.dumps(checklist)}\n\n# Measured from the views\n{json.dumps(sheet['measured'])}\n\n"
                 f"# Design brief\n{case.description}")
    if prev_code:
        parts.append(f"# Previous script\n```python\n{prev_code}```\n\n# Feedback\n{feedback}\n\n"
                     "Return the full corrected script.")
    if stage:  # staged build: only this part of the checklist is due now
        parts.append(f"# Build stage: {stage}")
    return extract_code(llm.chat(SYSTEM, parts, timeout=timeout, temperature=temperature, thinking=config.THINKING))
