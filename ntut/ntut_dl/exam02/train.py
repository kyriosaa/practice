"""Train a MaskablePPO Star Drop agent with a time budget.

    python train.py --tag cnn --arch cnn --minutes 70

Trains on random games only (StarDropVecEnv draws seeds >= 2**50, never test
seeds). Every --eval-every minutes it scores the current policy on the 200
practice games (stardrop.replay.evaluate) and keeps the best checkpoint.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "data", "stardrop"))
sys.path.insert(0, HERE)

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from stardrop.env import StarDropVecEnv
from stardrop.replay import evaluate
from stardrop_agent import StarDropExtractor


class ShapedVecEnv(StarDropVecEnv):
    """Optional penalty when a game is lost (the test score is unaffected)."""

    def __init__(self, *a, death_penalty=0.0, **k):
        super().__init__(*a, **k)
        self.death_penalty = death_penalty

    def step_wait(self):
        obs, rew, done, infos = super().step_wait()
        if self.death_penalty:
            for i in np.flatnonzero(done):
                if infos[i]["episode"]["l"] < 2000:
                    rew[i] -= self.death_penalty
        return obs, rew, done, infos


class Budget(BaseCallback):
    def __init__(self, minutes, out_dir, eval_every, log):
        super().__init__()
        self.limit, self.out, self.eval_every, self.log = minutes * 60, out_dir, eval_every * 60, log
        self.best = -1.0

    def _on_training_start(self):
        self.t0 = self.next_log = time.time()
        self.next_eval = self.t0 + self.eval_every

    def _eval(self, now):
        s = evaluate(self.model)
        m = float(s.mean())
        name = f"ckpt_{int((now - self.t0) / 60):03d}min_{m:.0f}"
        self.model.save(os.path.join(self.out, name))
        if m > self.best:
            self.best = m
            self.model.save(os.path.join(self.out, "best"))
        self.log(f"  EVAL {name}: practice mean {m:.1f} median {np.median(s):.0f} "
                 f"(best {self.best:.1f})")

    def _on_step(self):
        now = time.time()
        if now >= self.next_log:
            ep = [e["r"] for e in self.model.ep_info_buffer]
            ln = [e["l"] for e in self.model.ep_info_buffer]
            self.log(f"{(now - self.t0) / 60:5.1f} min {self.num_timesteps:>12,} steps "
                     f"{self.num_timesteps / max(now - self.t0, 1):7,.0f} steps/s  "
                     f"train games: score {np.mean(ep) if ep else float('nan'):7.0f} "
                     f"len {np.mean(ln) if ln else float('nan'):6.0f}  "
                     f"lr {self.model.policy.optimizer.param_groups[0]['lr']:.2e}")
            self.next_log += 60
        if now >= self.next_eval:
            self._eval(now)
            self.next_eval += self.eval_every
        return now - self.t0 < self.limit

    def _on_training_end(self):
        self._eval(time.time())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="cnn", choices=["cnn", "mlp"])
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--est-steps", type=float, default=100e6,
                    help="expected total steps, sets the LR / clip decay horizon")
    ap.add_argument("--n-envs", type=int, default=256)
    ap.add_argument("--n-steps", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=3e-5)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--death", type=float, default=0.0)
    ap.add_argument("--eval-every", type=float, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    out = os.path.join(HERE, "runs", a.tag)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a", buffering=1)

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")

    log(f"=== {a.tag}: {vars(a)}")
    env = ShapedVecEnv(n_envs=a.n_envs, seed=a.seed, death_penalty=a.death)

    # learning rate decays linearly from lr to lr_end over the wall-clock budget
    t_start = time.time()

    def lr_sched(progress_remaining):
        done = min(max((time.time() - t_start) / (a.minutes * 60), 0.0), 1.0)
        return a.lr + (a.lr_end - a.lr) * done

    TOTAL = 10 ** 10
    if a.resume:
        model = MaskablePPO.load(a.resume, env=env, device="cuda",
                                 custom_objects={"learning_rate": lr_sched, "lr_schedule": lr_sched,
                                                 "n_steps": a.n_steps, "batch_size": a.batch,
                                                 "n_epochs": a.epochs, "gamma": a.gamma})
        model.ent_coef = a.ent           # the branch may use a different entropy bonus
        log(f"resumed from {a.resume} at {model.num_timesteps:,} steps")
    else:
        model = MaskablePPO(
            "MlpPolicy", env,
            n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs,
            learning_rate=lr_sched, gamma=a.gamma, gae_lambda=0.95,
            ent_coef=a.ent, clip_range=0.2, max_grad_norm=0.5,
            policy_kwargs=dict(
                features_extractor_class=StarDropExtractor,
                features_extractor_kwargs=dict(arch=a.arch, channels=a.channels, out_dim=512),
                net_arch=dict(pi=[256], vf=[256]),
            ),
            device="cuda", seed=a.seed, verbose=0)
    n_par = sum(p.numel() for p in model.policy.parameters())
    log(f"policy parameters: {n_par:,}")
    model.learn(total_timesteps=TOTAL, callback=Budget(a.minutes, out, a.eval_every, log),
                reset_num_timesteps=not a.resume)
    model.save(os.path.join(out, "final"))
    log("done")


if __name__ == "__main__":
    main()
