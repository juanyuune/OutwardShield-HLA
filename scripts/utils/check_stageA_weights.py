"""Count the parameters in the shipped Stage-A checkpoint.

The paper reports 6,625 parameters per fold model. The checkpoint is a dict whose key
"stageA_models_5fold" holds the five fold state dicts (the same key the analysis scripts read).
It contains numpy objects, so torch.load needs weights_only=False. Only load this file from this
repository, and compare the printed SHA-256 with the value you expect.
Run from the repository root:  python scripts/utils/check_stageA_weights.py
"""
import hashlib
from pathlib import Path
import torch

p = Path(__file__).resolve().parents[1] / "weights" / "stageA_outward_exposure_locked.pt"
print("sha256:", hashlib.sha256(p.read_bytes()).hexdigest())
obj = torch.load(p, map_location="cpu", weights_only=False)
print("top-level keys:", list(obj.keys()) if isinstance(obj, dict) else type(obj).__name__)
models = obj["stageA_models_5fold"]
for i, sd in enumerate(models):
    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    print(f"fold model {i}: {n} tensor elements (paper: 6,625)")
print("Buffers, if any, are included in these counts; compare with trainable parameters only if totals differ.")
