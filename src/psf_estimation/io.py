"""Discovery and loading of KLA BBP defect/reference image pairs.

Expected file naming convention inside an input directory:
    DID_{id}_def.npy    -- target (defect) image
    DID_{id}_ref1.npy   -- reference image

Images are 12-bit, stored as 256x256 numpy arrays.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILENAME_RE = re.compile(r"^DID_(?P<id>[^_]+)_(?P<role>def|ref1)\.npy$")

EXPECTED_SHAPE = (256, 256)
MAX_12BIT_VALUE = 4095


@dataclass(frozen=True)
class DefectRefPair:
    id: str
    def_path: Path
    ref_path: Path


def find_pairs(input_dir: Path) -> list[DefectRefPair]:
    """Scan `input_dir` and pair up def/ref1 files sharing the same id.

    Raises ValueError if a def or ref1 file is missing its counterpart.
    """
    def_paths: dict[str, Path] = {}
    ref_paths: dict[str, Path] = {}

    for path in sorted(input_dir.glob("DID_*.npy")):
        match = FILENAME_RE.match(path.name)
        if not match:
            continue
        did = match.group("id")
        if match.group("role") == "def":
            def_paths[did] = path
        else:
            ref_paths[did] = path

    missing_ref = def_paths.keys() - ref_paths.keys()
    missing_def = ref_paths.keys() - def_paths.keys()
    if missing_ref:
        raise ValueError(f"def image(s) missing ref1 counterpart: {sorted(missing_ref)}")
    if missing_def:
        raise ValueError(f"ref1 image(s) missing def counterpart: {sorted(missing_def)}")

    return [DefectRefPair(id=did, def_path=def_paths[did], ref_path=ref_paths[did]) for did in sorted(def_paths)]


def load_image(path: Path) -> np.ndarray:
    """Load and validate a single 12-bit 256x256 image."""
    image = np.load(path)
    if image.shape != EXPECTED_SHAPE:
        raise ValueError(f"{path}: expected shape {EXPECTED_SHAPE}, got {image.shape}")
    if image.min() < 0 or image.max() > MAX_12BIT_VALUE:
        raise ValueError(f"{path}: pixel values out of 12-bit range [0, {MAX_12BIT_VALUE}]")
    return image
