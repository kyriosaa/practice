"""Load the Star Drop agent of student 114998411 and play it.

Files needed next to this script:
    114998411_stardrop_final.zip   the MaskablePPO model (stable-baselines3 / sb3-contrib)
    stardrop_agent.py              the model's feature extractor (pure torch, needed to load it)

The agent is a plain MaskablePPO policy: each move is one forward pass of the
network on `batch.obs()` (the standard 594-number observation) and the most
likely legal column (`model.predict(obs, action_masks=..., deterministic=True)`).
No simulator, no search. The extra features are computed inside the network.

Usage (stardrop package importable, or pass its folder):
    python run_model.py [path/to/stardrop_package_folder]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                     # for stardrop_agent.py
if len(sys.argv) > 1:
    sys.path.insert(0, os.path.abspath(sys.argv[1]))

import torch
from sb3_contrib import MaskablePPO

import stardrop_agent  # noqa: F401  (registers StarDropExtractor for unpickling)
from stardrop.replay import evaluate, make_submission

model = MaskablePPO.load(
    os.path.join(HERE, "114998411_stardrop_final.zip"),
    device="cuda" if torch.cuda.device_count() > 0 else "cpu",
    # training-only schedules are not needed to play
    custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
                    "clip_range": lambda _: 0.2})

s = evaluate(model)
print(f"practice games: mean {s.mean():.1f}, median {sorted(s)[len(s) // 2]:.0f}")
make_submission(model, "114998411", "FINAL-2026", path=os.path.join(HERE, "submission_check.csv"))
