"""Default locations inside the repository. Override with EORESTORE_WEIGHTS and EORESTORE_THIRD_PARTY."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("EORESTORE_WEIGHTS", REPO_ROOT / "weights"))
THIRD_PARTY = Path(os.environ.get("EORESTORE_THIRD_PARTY", REPO_ROOT / "third_party"))

SCORER_MEMBERS = [WEIGHTS / "scorer" / f"member_{i}.safetensors" for i in range(7)]
DINOV3_REPO = THIRD_PARTY / "dinov3"
DINOV3_WEIGHTS = WEIGHTS / "dinov3" / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
