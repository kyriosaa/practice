"""Score checkpoints on the 200 practice games (never test or training games).

    python eval_ckpts.py runs/*/ckpt_*.zip runs/*/final.zip
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "data", "stardrop"))
sys.path.insert(0, HERE)

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from stardrop.replay import evaluate
from stardrop_agent import StarDropExtractor  # noqa: F401  (needed to unpickle)

LOAD = dict(device="cuda" if torch.cuda.is_available() else "cpu",
            custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
                            "clip_range": lambda _: 0.2})

paths = []
for pat in sys.argv[1:] or ["runs/*/*.zip"]:
    paths += sorted(glob.glob(pat))
res = []
for p in paths:
    m = MaskablePPO.load(p, **LOAD)
    s = evaluate(m)
    res.append((s.mean(), p))
    print(f"{p:50s} mean {s.mean():8.1f}  median {np.median(s):6.0f}  min {s.min():5.0f}", flush=True)
if res:
    print("BEST", max(res))
