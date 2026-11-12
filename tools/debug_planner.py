"""Call the planner once for one test case and print each raw model reply, its length and how long it took.

    OPENAI_BASE_URL=... OPENAI_API_KEY=... OPENAI_MODEL=... python tools/debug_planner.py artifacts/inputs/test_case_8
"""
import json
import sys
import time
from pathlib import Path

from agentic_cad import features, llm, planner
from agentic_cad.io import load_cases

if __name__ == "__main__":
    case_dir = Path(sys.argv[1])
    case = next(c for c in load_cases(case_dir.parent) if c.name == case_dir.name)
    chat = llm.chat

    def traced(system, parts, **kwargs):
        start = time.monotonic()
        try:
            text = chat(system, parts, **kwargs)
        except Exception as exc:
            print(f"--- call failed after {time.monotonic() - start:.0f} s: {type(exc).__name__}: {exc}")
            raise
        print(f"--- reply after {time.monotonic() - start:.0f} s, {len(text)} chars:\n{text[:3000]}\n")
        return text

    llm.chat = traced  # chat_json looks chat up at call time, so the planner's calls go through here
    print("--- parsed checklist:\n" + json.dumps(planner.plan(case, features.read(case), timeout=600), indent=1)[:3000])
