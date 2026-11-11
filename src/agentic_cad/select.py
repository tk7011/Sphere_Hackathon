"""Stage 7: keep the best candidate. The output file is only ever replaced by a higher proxy score."""
import os
import shutil
from pathlib import Path


def save_if_better(candidate: Path, total: float, out_path: Path, best: float | None) -> bool:
    if best is not None and total <= best:
        return False
    tmp = out_path.with_name(out_path.name + ".tmp")
    shutil.copyfile(candidate, tmp)
    os.replace(tmp, out_path)  # atomic: a killed run never leaves a half-written .stp
    return True
