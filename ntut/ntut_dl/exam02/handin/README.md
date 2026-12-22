# Star Drop agent — 114998411

| File | What it is |
|---|---|
| `114998411_stardrop_final.zip` | The trained agent: an sb3-contrib `MaskablePPO` model |
| `stardrop_agent.py` | Its feature extractor (pure torch). It must be importable to load the model |
| `run_model.py` | Loads the model, scores it on the practice games, and writes the submission with `make_submission` |

## How to run

```
pip install "sb3-contrib>=2.3"        # torch, gymnasium, numpy, numba as usual
python run_model.py path/to/stardrop   # the folder that contains the stardrop package
```

You can also load it yourself (the `custom_objects` drop the training-only schedules):

```python
import stardrop_agent                      # registers StarDropExtractor
from sb3_contrib import MaskablePPO
model = MaskablePPO.load("114998411_stardrop_final.zip", device="cpu",
                         custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0,
                                         "clip_range": lambda _: 0.2})
make_submission(model, "114998411", "FINAL-2026")
```

## How the agent plays

The agent is a plain `MaskablePPO` policy. Each move is one forward pass on
the standard 594-number `batch.obs()`, followed by the most likely legal
column (`model.predict(obs, action_masks=batch.masks(), deterministic=True)`,
exactly as `stardrop.replay.model_policy` calls it). It uses no simulator, no
search and no seed knowledge.

The extra inputs are computed inside the network from that observation:
column heights, equal-neighbour counts for the current and next tile, and
the board relative to the current tile.

The model was trained only on the random games of `StarDropVecEnv`. CPU and
GPU play give the same columns: we checked that the two submission files are
byte-identical.

Tested with Python 3.13, torch 2.6.0, stable-baselines3 / sb3-contrib 2.6.0,
and gymnasium 1.1.1.
