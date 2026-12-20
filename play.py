"""
play.py – Watch a trained agent play (greedy, no exploration).

Usage:
    python play.py --load dino_agent_final.pth
"""

import argparse
import pygame

from dino_env import DinoEnv
from agent    import DQNAgent


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--load", type=str, default="checkpoints/best_coords.pth")
    p.add_argument("--fps",  type=int, default=60)
    p.add_argument("--obs",  type=str, default="coords",
                   choices=["coords", "vision", "stereo"])
    return p.parse_args()


def play():
    args  = parse_args()
    env   = DinoEnv(render=True, fps=args.fps, obs_mode=args.obs)
    agent = DQNAgent(n_obs=env.N_OBS, hidden=128 if args.obs == "coords" else 256)
    agent.load(args.load)
    agent.eps = 0.0   # pure greedy

    while True:
        state = env.reset(randomize_speed=False)   # start at INIT_SPEED, just like real play
        done  = False
        steps = 0
        while not done:
            action            = agent.select_action(state)
            state, _, done    = env.step(action)
            steps            += 1
        print(f"Score: {steps}")

    pygame.quit()


if __name__ == "__main__":
    play()
