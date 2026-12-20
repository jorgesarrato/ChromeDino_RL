"""
train.py – Training loop with prioritized speed curriculum.

Speed range is divided into N_BUCKETS bins. Each bucket tracks a smoothed
survival score. Sampling probability is inversely proportional to score, so
the agent spends more time on speeds where it currently underperforms.

"""

import argparse
import os
import random
import numpy as np
import pygame

from dino_env import DinoEnv, INIT_SPEED, MAX_SPEED
from agent    import DQNAgent
from eval     import evaluate


# ---------------------------------------------------------------------------
# Speed curriculum
# ---------------------------------------------------------------------------
class SpeedCurriculum:

    def __init__(self, n_buckets: int = 5, ema_alpha: float = 0.2):
        self.n       = n_buckets
        self.alpha   = ema_alpha                        # EMA smoothing factor
        self.edges   = np.linspace(INIT_SPEED, MAX_SPEED, n_buckets + 1)
        self.scores  = np.ones(n_buckets) * 50.0       # initialise optimistically
        self._last   = None                             # bucket used this episode

    def sample_speed(self) -> float:
        """Pick a bucket (weighted by difficulty) then sample uniformly within it."""
        weights  = 1.0 / (self.scores + 1e-6)
        weights /= weights.sum()
        self._last = np.random.choice(self.n, p=weights)
        lo, hi     = self.edges[self._last], self.edges[self._last + 1]
        return random.uniform(lo, hi)

    def update(self, steps: int):
        """Call with the number of steps survived after each episode."""
        if self._last is not None:
            self.scores[self._last] = (
                (1 - self.alpha) * self.scores[self._last] + self.alpha * steps
            )

    def summary(self) -> str:
        parts = []
        for i in range(self.n):
            lo, hi = self.edges[i], self.edges[i + 1]
            parts.append(f"  [{lo:.0f}-{hi:.0f}]: avg={self.scores[i]:.1f}")
        return "\n".join(parts)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes",   type=int,   default=300)
    p.add_argument("--no-render",  action="store_true")
    p.add_argument("--fps",        type=int,   default=60)
    p.add_argument("--save-every", type=int,   default=50)
    p.add_argument("--buckets",    type=int,   default=35,
                   help="Number of speed buckets for curriculum sampling")
    p.add_argument("--max-steps",  type=int,   default=3000,
                   help="Max steps per episode (prevents easy-speed episodes running forever)")
    p.add_argument("--obs",        type=str,   default="coords",
                   choices=["coords", "vision", "stereo"])
    p.add_argument("--eval-every", type=int,   default=100,
                   help="Greedy eval (from INIT_SPEED) every N episodes; keeps best model")
    p.add_argument("--eval-episodes", type=int, default=15,
                   help="Episodes per greedy eval. Survival is bimodal (cap-hit vs early death), "
                        "so 5 is too few — the mean is dominated by lucky cap-hits.")
    p.add_argument("--patience",   type=int,   default=8,
                   help="Stop if median eval doesn't improve for this many evals (0=never). "
                        "The policy peaks then drifts once epsilon floors; this preserves the peak.")
    p.add_argument("--gamma",      type=float, default=0.99,
                   help="Discount. At 0.99 the +1/step survival stream saturates Q near the "
                        "ceiling (~100) so survival transitions give ~0 TD signal and the value "
                        "function can't discriminate actions. Lower (e.g. 0.95) sharpens credit "
                        "for imminent death — the pre-obstacle frames where the action matters.")
    p.add_argument("--eps-end",    type=float, default=0.02,
                   help="Exploration floor. Higher (e.g. 0.1) keeps death transitions flowing "
                        "into replay after convergence, preventing Q-collapse toward the survival ceiling.")
    p.add_argument("--ckpt-dir",   type=str,   default="checkpoints",
                   help="Where to write checkpoints. Use a fresh dir for experiments so you "
                        "never clobber a good best_<mode>.pth (the recurring footgun).")
    p.add_argument("--load",       type=str,   default=None)
    p.add_argument("--eps",        type=float, default=None,
                   help="Starting epsilon (use when resuming from a checkpoint)")
    return p.parse_args()

def train():
    args       = parse_args()
    render     = not args.no_render
    env        = DinoEnv(render=render, fps=args.fps, obs_mode=args.obs)
    hidden     = 128 if args.obs == "coords" else 256
    agent      = DQNAgent(n_obs=env.N_OBS, hidden=hidden,
                          eps_end=args.eps_end, gamma=args.gamma)
    curriculum = SpeedCurriculum(n_buckets=args.buckets)

    if args.load:
        agent.load(args.load)
    if args.eps is not None:
        agent.eps = args.eps

    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_eval = 0.0          # best median-survival seen (selection metric, robust to lucky cap-hits)
    since_improved = 0       # evals since last improvement, for patience early-stop
    scores = []

    for ep in range(1, args.episodes + 1):
        start_speed = curriculum.sample_speed()
        state = env.reset(randomize_speed=False)
        env.game.game_speed = start_speed
        state = env._get_state()

        steps = 0
        while True:
            action                   = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.store(state, action, reward, next_state, done)
            agent.learn()
            state  = next_state
            steps += 1
            if done or steps >= args.max_steps:
                break

        agent.end_episode()
        curriculum.update(steps)
        scores.append(steps)

        bucket_lo = curriculum.edges[curriculum._last]
        bucket_hi = curriculum.edges[curriculum._last + 1]
        end_speed = env.game.game_speed
        print(
            f"[Ep {ep:4d}]  start={start_speed:5.1f}→end={end_speed:5.1f}"
            f" (bucket {bucket_lo:.0f}-{bucket_hi:.0f})"
            f"  steps={steps:5d}  ε={agent.eps:.3f}"
            f"  avg100={sum(scores[-100:]) / min(len(scores), 100):.1f}"
        )

        if ep % args.save_every == 0:
            agent.save(f"{args.ckpt_dir}/dino_{args.obs}_ep{ep}.pth")
            print("\n── Curriculum scores ──")
            print(curriculum.summary())

        if ep % args.eval_every == 0:
            ev = evaluate(agent, env, episodes=args.eval_episodes,
                          max_steps=10_000, verbose=False)
            metric = np.median(ev)   # median, not mean: robust to bimodal lucky cap-hits
            print(f"[Eval ep {ep}] median={metric:.0f} mean={ev.mean():.0f}"
                  f" min={ev.min()} max={ev.max()}  (best median {best_eval:.0f})")
            if metric > best_eval:
                best_eval = metric
                since_improved = 0
                agent.save(f"{args.ckpt_dir}/best_{args.obs}.pth")
            else:
                since_improved += 1
                if args.patience and since_improved >= args.patience:
                    print(f"[Early stop] median eval hasn't improved in {args.patience} "
                          f"evals; best={best_eval:.0f}. Stopping at ep {ep}.")
                    break

    agent.save(f"{args.ckpt_dir}/dino_{args.obs}_final.pth")
    print("\n── Final curriculum scores ──")
    print(curriculum.summary())
    pygame.quit()


if __name__ == "__main__":
    train()
