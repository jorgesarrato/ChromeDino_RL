"""
dino_env.py – Gym-style wrapper around DinoGame.

State (5 floats, all normalised to [0, 1]):
  0: distance to next obstacle / SCREEN_WIDTH      (1.0 if no obstacle)
  1: obstacle height (top of rect) / SCREEN_HEIGHT
  2: obstacle type   (0=small cactus, 1=large cactus, 2=bird)
  3: dino y position / SCREEN_HEIGHT
  4: dino is_jumping (0 or 1)

Actions (3 discrete):
  0 – do nothing
  1 – jump  (K_UP)
  2 – duck  (K_DOWN)
"""

import os
import random

import pygame
import numpy as np
from game import (DinoGame, VisualizationConfig, load_assets,
                  SCREEN_WIDTH, SCREEN_HEIGHT, INIT_SPEED, MAX_SPEED, N_RAYS)


# Fake key-press object so we can feed actions without a real keyboard.
class _FakeKeys:
    def __init__(self, up=False, down=False):
        self._up   = up
        self._down = down

    def __getitem__(self, key):
        if key == pygame.K_UP:
            return self._up
        if key == pygame.K_DOWN:
            return self._down
        return False


ACTION_KEYS = [
    _FakeKeys(up=False, down=False),  # 0 – run
    _FakeKeys(up=True,  down=False),  # 1 – jump
    _FakeKeys(up=False, down=True),   # 2 – duck
]

def _compute_jump_duration(gravity: float = 3.0, jump_velocity: float = 25.0,
                            y_pos: float = 310.0) -> float:
    """
    Simulate the dino jump arc and return its duration in frames.
    Mirrors game.py's _apply_gravity exactly (gravity*0.6 up, gravity*1.0 down).
    Called once at import time so _get_state can use it as a constant.
    """
    y, vy = y_pos, -jump_velocity
    frames = 0
    for _ in range(10_000):
        y  += vy
        vy += gravity * 0.6 if vy < 0 else gravity * 1.0
        frames += 1
        if y >= y_pos:
            return float(frames)
    return 30.0  # fallback


class DinoEnv:
    """Thin wrapper – call reset() then step(action) in a loop.

    obs_mode:
      "coords" – 7 hand-crafted features (see _get_state)
      "vision" – one eye: 33-ray RGB vision, 2 stacked frames + 4 proprio = 202
      "stereo" – two eyes (vertical parallax): 2×33-ray RGB, 2 frames + 4 = 400
    """

    N_ACTIONS = 3

    # Vertical eye offsets (px) for stereo parallax; single centred eye otherwise.
    _EYES = {"vision": [(0, 0)], "stereo": [(0, -12), (0, 12)]}

    def __init__(self, render: bool = True, fps: int = 60, obs_mode: str = "coords"):
        if not render:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        self.obs_mode      = obs_mode
        self.render_game   = render
        self.fps           = fps
        self.clock         = None
        self.game          = None
        self._prev_obs_x   = None   # tracks obstacle x to detect clears
        self._prev_vision  = None   # previous vision frame (frame stacking)
        if obs_mode == "coords":
            self.N_OBS = 7
        else:
            per_frame  = len(self._EYES[obs_mode]) * N_RAYS * 3
            self.N_OBS = 2 * per_frame + 4   # 2 stacked frames + 4 proprio (incl. speed)

    # ------------------------------------------------------------------
    def _init(self):
        """One-time setup: pygame, assets, game window."""
        pygame.init()
        load_assets()
        self.clock = pygame.time.Clock()
        vis = VisualizationConfig(simple_rects=True, show_help=False)
        self.game = DinoGame(vis_config=vis)
        # Patch lose() so it never calls pygame.quit() mid-training.
        self.game.lose = lambda: None

    # ------------------------------------------------------------------
    def reset(self, randomize_speed: bool = True) -> np.ndarray:
        if self.game is None:
            self._init()
        else:
            self.game.reset()
            self.game.lose = lambda: None

        if randomize_speed:
            self.game.game_speed = random.uniform(INIT_SPEED, MAX_SPEED)

        self._prev_obs_x  = None
        self._prev_vision = None
        return self._get_state()

    # ------------------------------------------------------------------
    def step(self, action: int):
        """Returns (next_state, reward, done)."""
        # Obstacle right edge before update — used to detect a clean clear.
        # Only one obstacle exists at a time and it isn't removed until fully
        # off-screen, so obstacles[0] is the same object before and after update.
        right_before = self.game.obstacles[0].rect.right if self.game.obstacles else None

        self.game.update(ACTION_KEYS[action])

        # Pump events so the window stays responsive.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit

        if self.render_game:
            self.game.render()
            self.clock.tick(self.fps)

        done = self.game.done

        # Reward shaping: +1 per frame, -100 for dying, +50 for clearing an obstacle.
        # The clear bonus gives the value function per-obstacle structure — without it
        # reward is a flat +1/step, Q≈100 nearly everywhere, and the greedy argmax is
        # noise-dominated (see HANDOFF late-epoch degradation diagnosis).
        reward = -100.0 if done else 1.0
        if not done and right_before is not None and self.game.obstacles:
            dino_left = self.game.dinosaur.dino_rect.left
            right_after = self.game.obstacles[0].rect.right
            # Obstacle right edge just crossed behind the dino → cleared without collision.
            if right_before >= dino_left > right_after:
                reward += 50.0

        state = self._get_state()
        return state, reward, done

    # Jump arc duration in frames (fixed by physics constants in game.py).
    # Measured by simulating: launch at -25, gravity 0.6 up / 1.0 down, land at Y_POS=310.
    _JUMP_DURATION_FRAMES = _compute_jump_duration()

    # ------------------------------------------------------------------
    def _vision_frame(self) -> np.ndarray:
        """One vision snapshot: per-eye 33-ray RGB colours, flattened, in [0,1]."""
        frames = [
            self.game.get_vision(None, draw=False, return_color=True,
                                 origin_offset=eye).ravel() / 255.0
            for eye in self._EYES[self.obs_mode]
        ]
        return np.concatenate(frames).astype(np.float32)

    def _proprio(self) -> np.ndarray:
        """Body sense: grounded, jump progress, y-velocity, game speed (all in [0,1])."""
        dino = self.game.dinosaur
        is_grounded   = float(dino.state != 'jumping')
        jump_progress = 0.0 if is_grounded else float(
            np.clip(1.0 - (dino.y_velocity / -dino.jump_velocity), 0.0, 1.0)
        )
        vel_norm = float(np.clip(
            (dino.y_velocity + dino.jump_velocity) / (dino.jump_velocity * 2.5), 0.0, 1.0
        ))
        # game speed — without this, vision must infer velocity from 2-frame parallax,
        # which the 15→50 speed ramp punishes. Coords obs has the same signal.
        speed_norm = float(np.clip(
            (self.game.game_speed - INIT_SPEED) / (MAX_SPEED - INIT_SPEED), 0.0, 1.0
        ))
        return np.array([is_grounded, jump_progress, vel_norm, speed_norm], dtype=np.float32)

    def _get_state(self) -> np.ndarray:
        if self.obs_mode != "coords":
            cur = self._vision_frame()
            prev = self._prev_vision if self._prev_vision is not None else cur
            self._prev_vision = cur
            return np.concatenate([prev, cur, self._proprio()])
        return self._get_coords_state()

    def _get_coords_state(self) -> np.ndarray:
        """
        7 features, all in [0, 1]:

          0  tti_norm      – frames_to_impact / JUMP_DURATION
                             < 1  → obstacle arrives before jump completes (too late to jump)
                             ~ 1  → perfect jump timing window
                             > 1  → plenty of time, wait
          1  is_grounded   – 1 if dino can act (run/duck), 0 if mid-jump
          2  jump_progress – how far through the jump arc we are (0=ground, 1=peak+landed)
                             lets agent know if it's safe to land before obstacle arrives
          3  vel_norm      – y_velocity normalised to [-1, 1] then mapped to [0, 1]
                             captures exact arc position better than dino_y
          4  is_bird       – 1 if next obstacle is a bird (duck, don't jump)
          5  is_cactus     – 1 if next obstacle is a cactus (jump, don't duck)
          6  speed_norm    – normalised game speed [0, 1]
        """
        dino  = self.game.dinosaur
        obs   = self.game.obstacles
        speed = self.game.game_speed
        jd    = self._JUMP_DURATION_FRAMES

        # --- dino state ---
        is_grounded   = float(dino.state != 'jumping')
        jump_progress = 0.0 if is_grounded else float(
            np.clip(1.0 - (dino.y_velocity / -dino.jump_velocity), 0.0, 1.0)
        )
        # y_velocity: negative = going up, positive = coming down
        # normalise actual range [-jump_velocity, +jump_velocity*1.5ish] → [0,1]
        vel_norm = float(np.clip((dino.y_velocity + dino.jump_velocity) / (dino.jump_velocity * 2.5), 0.0, 1.0))

        # --- obstacle features ---
        if obs:
            o       = obs[0]
            px_dist = max(o.rect.x - dino.dino_rect.right, 0)
            otype   = type(o).__name__
            is_bird   = float(otype == 'Bird')
            is_cactus = float(otype in ('SmallCactus', 'LargeCactus'))
        else:
            px_dist   = SCREEN_WIDTH
            is_bird   = 0.0
            is_cactus = 0.0

        # frames until obstacle reaches dino, normalised by jump duration
        frames_to_impact = px_dist / (speed + 1e-6)
        tti_norm = float(np.clip(frames_to_impact / (jd + 1e-6), 0.0, 3.0) / 3.0)

        speed_norm = (speed - INIT_SPEED) / (MAX_SPEED - INIT_SPEED)

        return np.array(
            [tti_norm, is_grounded, jump_progress, vel_norm, is_bird, is_cactus, speed_norm],
            dtype=np.float32,
        )
