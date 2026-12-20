"""
eval.py – Headless greedy evaluation in increasing-velocity mode.

Runs N episodes starting at INIT_SPEED (speed ramps up as in real play)
and reports steps survived.

Usage:
    python eval.py --load dino_agent_final.pth --episodes 10
"""

import argparse
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--load",     type=str, default="dino_agent_final.pth")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=20_000)
    p.add_argument("--obs",      type=str, default="coords",
                   choices=["coords", "vision", "stereo"])
    return p.parse_args()


def evaluate(agent, env, episodes=10, max_steps=20_000, verbose=True):
    from collections import defaultdict
    old_eps, agent.eps = agent.eps, 0.0
    scores = []
    per_speed = defaultdict(list)   # int(speed at episode end) -> [steps survived]
    for ep in range(episodes):
        state = env.reset(randomize_speed=False)
        steps = 0
        done = False
        while not done and steps < max_steps:
            state, _, done = env.step(agent.select_action(state))
            steps += 1
        scores.append(steps)
        per_speed[int(env.game.game_speed)].append(steps)
        if verbose:
            print(f"  eval ep {ep + 1}: {steps} steps (end speed {env.game.game_speed:.1f})")
    agent.eps = old_eps
    scores = np.array(scores)
    if verbose:
        print(f"mean={scores.mean():.0f}  median={np.median(scores):.0f}  "
              f"min={scores.min()}  max={scores.max()}")
        # Per-speed breakdown: where the greedy policy actually dies. A cliff at some
        # bucket = perception limit; flat coverage = only training stability remains.
        print("per-end-speed (bucket: n episodes, median steps):")
        for b in sorted(per_speed):
            xs = per_speed[b]
            print(f"  [{b}-{b + 1}] n={len(xs)} median_steps={int(np.median(xs))}")
    return scores


if __name__ == "__main__":
    from dino_env import DinoEnv
    from agent import DQNAgent

    args = parse_args()
    env = DinoEnv(render=False, obs_mode=args.obs)
    agent = DQNAgent(n_obs=env.N_OBS, hidden=128 if args.obs == "coords" else 256)
    agent.load(args.load)
    evaluate(agent, env, args.episodes, args.max_steps)
