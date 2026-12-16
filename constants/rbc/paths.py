"""Canonical input-data paths for red-blood-cell workflows."""

import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

# RBC meshes, one subdirectory per cell class (for example 0.00_discocyte/).
# Defaults to data/rbc/; set RBC_DATA_DIR to use a directory elsewhere.
# See data/rbc/README.md for the expected layout.
RBC_DATA_DIR = Path(
    os.environ.get("RBC_DATA_DIR") or REPOSITORY_ROOT / "data" / "rbc"
).expanduser()
