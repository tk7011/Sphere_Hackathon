"""Load one test case: description.md, facts.json, the 8 views and the optional context.png."""
import json
import re
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FACTS = ("bounding_box_mm", "volume_mm3", "through_holes_genus")


@dataclass
class Case:
    name: str  # test_case_<n>
    path: Path
    description: str
    facts: dict
    views: dict[str, Path]  # "view_0_front" -> png
    context: Path | None

    @property
    def bbox(self) -> tuple[float, float, float]:
        box = self.facts.get("bounding_box_mm")
        if box:
            return (box["x"], box["y"], box["z"])
        # facts.json missing or broken: the brief states the envelope too; last resort is a 10 mm cube
        m = re.search(r"Envelope:\W*([\d.]+)\s*x\s*([\d.]+)\s*x\s*([\d.]+)", self.description)
        return tuple(float(g) for g in m.groups()) if m else (10.0, 10.0, 10.0)

    @property
    def complete(self) -> bool:
        """facts.json has what the validator and the proxies need."""
        return all(key in self.facts for key in REQUIRED_FACTS)

    @property
    def targets(self) -> dict:
        return {"bbox": list(self.bbox), "volume_mm3": self.facts["volume_mm3"],
                "genus": self.facts["through_holes_genus"]}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def load_cases(input_dir: Path) -> list[Case]:
    cases = []
    for case_dir in input_dir.glob("test_case_*"):
        if not case_dir.is_dir():
            continue
        try:
            facts = json.loads(_read(case_dir / "facts.json"))
        except ValueError:
            facts = {}
        context = case_dir / "context.png"
        cases.append(Case(
            name=case_dir.name,
            path=case_dir,
            description=_read(case_dir / "description.md"),
            facts=facts if isinstance(facts, dict) else {},
            views={p.stem: p for p in sorted((case_dir / "images").glob("view_*.png"))},
            context=context if context.is_file() else None,
        ))
    return sorted(cases, key=lambda c: (len(c.name), c.name))
