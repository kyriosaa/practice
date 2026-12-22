"""Builds 114998411_stardrop.ipynb (the hand-in notebook) from the code used
for training. Run it, then execute the notebook so it carries its outputs:

    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace 114998411_stardrop.ipynb
"""
import nbformat as nbf

HERE = __file__.rsplit("\\", 1)[0].rsplit("/", 1)[0]
agent_src = open(f"{HERE}/stardrop_agent.py", encoding="utf-8").read()
train_src = open(f"{HERE}/train.py", encoding="utf-8").read()

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Star Drop — final exam (114998411)

Reinforcement-learning agent for *Star Drop*, trained with **MaskablePPO**
(sb3-contrib) on random games only (`StarDropVecEnv`, seeds >= 2**50).

What changed from the tutorial baseline:

* **Features computed inside the network** from the standard 594-number
  observation (a custom SB3 `BaseFeaturesExtractor`), so the model still
  plugs straight into `make_submission(model, ...)` and every move is **one
  forward pass, the most likely legal column, no search / look-ahead**:
  board planes, the board *relative to the current tile*, cells equal to the
  current / next tile, column heights, and for every column how many equal
  neighbours the current and the next tile would land next to.
* **More parallel games**: 256 -> 1024 games per process (the per-step
  Python overhead of SB3 was the bottleneck: ~11k -> ~23k steps/s).
* A **survival-shaped** branch: a penalty when a game is lost (worth 100
  game points) and a longer horizon (gamma 0.998). The test score is always
  the plain game score.
* Checkpoints scored on the 200 **practice games** (never training or test
  games); the best one is submitted.

Training ran as a script (`train.py`, full source below) on a local RTX 4060
Laptop GPU (plus one parallel run on a Kaggle GPU); its logs are printed in
section 3. Set `TRAIN = True` to retrain from this notebook.""")

md("## 0. Setup")
code("""import glob, os, sys, time
import numpy as np, torch
# the stardrop package from the competition data
for p in ["data/stardrop", "/kaggle/input/115-1-dl-app-final/stardrop"]:
    if os.path.exists(os.path.join(p, "stardrop", "engine.py")):
        sys.path.insert(0, os.path.abspath(p)); break
sys.path.insert(0, os.path.abspath("."))
from stardrop import engine as E
from stardrop.env import StarDropVecEnv
from stardrop.replay import evaluate, make_submission
from sb3_contrib import MaskablePPO
print("stardrop from", os.path.dirname(E.__file__), "| GPU:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")""")
code("""STUDENT_ID = "114998411"
COURSE_CODE = "FINAL-2026\"""")

md("## 1. Baselines on the 200 practice games")
code("""def random_agent(batch):
    m = batch.masks()
    return (np.random.random(m.shape) * m).argmax(1)
s = evaluate(random_agent)
print(f"random agent: mean {s.mean():.0f}, median {np.median(s):.0f}")""")

md("""## 2. The agent: feature extractor (`stardrop_agent.py`)

Everything below is computed in torch from the observation the environment
gives (`batch.obs()`), inside the policy network.""")
code("%%writefile stardrop_agent.py\n" + agent_src)
code("""import importlib, stardrop_agent
importlib.reload(stardrop_agent)
# sanity check: the 'equal neighbours on landing' feature agrees with the game rules
b = E.Batch(256)
for i in range(256): b.reset(i, 2**50 + i)
rng = np.random.default_rng(0)
for _ in range(30):
    m = b.masks(); b.step((rng.random(m.shape) * m).argmax(1))
o = torch.tensor(b.obs())
_, ex, ce, cs, _, _ = stardrop_agent.decode(o)
cf = stardrop_agent.column_features(ex, ce, cs)
bad = n = 0
for g in np.flatnonzero(~b.done):
    cur = b.cur[g]
    if cur == E.STAR: continue
    for c in range(5):
        h = E.height(b.board[g], c)
        if h >= 7: continue
        k = (h > 0 and b.board[g, h-1, c] == cur) + (c > 0 and b.board[g, h, c-1] == cur) + (c < 4 and b.board[g, h, c+1] == cur)
        n += 1; bad += abs(cf[g, c, 0].item() * 3 - k) > 1e-4
print(f"feature check: {bad} mismatches out of {n}")""")

md("""## 3. Training (`train.py`)

Schedule actually run (all MaskablePPO, same feature extractor):

| run | start from | envs x n_steps | batch | gamma | loss penalty | minutes |
|---|---|---|---|---|---|---|
| `mlp` | scratch | 256 x 128 | 4096 | 0.995 | 0 | 23 |
| `cnn64` | scratch (CNN head, 64 ch) | 256 x 128 | 4096 | 0.995 | 0 | 10, stopped (slower, 558 vs 1448) |
| `mlp_big` | `mlp` 20-min checkpoint | 1024 x 64 | 8192 | 0.995 | 0 | 25 |
| `mlp_surv` | `mlp` 20-min checkpoint | 1024 x 64 | 8192 | 0.998 | 10 (x0.1 reward scale) | 28 |
| `k_mlp`, `k_cnn64` | scratch, on a Kaggle GPU | 256 x 128 | 4096 | 0.995 | 0 | 50 |

Common: lr 3e-4 -> 3e-5 linear in wall-clock time (2.3e-4 -> 2e-5 for the
branches), GAE 0.95, ent_coef 0.01, clip 0.2, 4 epochs, pi/vf heads [256]
on a 512-unit shared feature layer.""")
code("%%writefile train.py\n" + train_src)
code("""TRAIN = False      # True: retrain here (about 50 minutes)
if TRAIN:
    !python train.py --tag mlp --arch mlp --minutes 23\n    !python train.py --tag mlp_surv --resume runs/mlp/ckpt_020min_2700.zip --minutes 28 --n-envs 1024 --n-steps 64 --batch 8192 --gamma 0.998 --death 10 --lr 2.3e-4 --lr-end 2e-5
for f in sorted(glob.glob("runs/*/train.log")):
    print(f"----- {f}"); print(open(f).read())""")

md("## 4. Pick the best checkpoint on the practice games")
code("""from stardrop_agent import StarDropExtractor   # needed to load the models
LOAD = dict(device="cuda" if torch.cuda.is_available() else "cpu",
            custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.2})
results = []
for path in sorted(glob.glob("runs/*/ckpt_*.zip")) + sorted(glob.glob("runs/*/final.zip")):
    m = MaskablePPO.load(path, **LOAD)
    s = evaluate(m)
    results.append((s.mean(), path))
    print(f"{path:45s} practice mean {s.mean():8.1f}  median {np.median(s):6.0f}")
best_score, best_path = max(results)
print(f"\\nbest: {best_path} ({best_score:.1f})")""")
code("""model = MaskablePPO.load(best_path, **LOAD)
s = evaluate(model)
print(f"chosen agent on the practice games: mean {s.mean():.0f}, median {np.median(s):.0f}, "
      f"min {s.min():.0f}, best {s.max():.0f}")""")

md("## 5. Submission")
code("""make_submission(model, STUDENT_ID, COURSE_CODE, path="submission.csv")
model.save(f"{STUDENT_ID}_stardrop_final")""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, f"{HERE}/114998411_stardrop.ipynb")
print("wrote 114998411_stardrop.ipynb")
