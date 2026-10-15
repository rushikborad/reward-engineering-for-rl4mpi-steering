"""Experiment 9 — the 2D version of the focus-coil environment.

This is the SAME environment type as the 3D experiments (Experiments 1-3 and 8): the same MuJoCo model, the same
book-calibrated focus-field dynamics (the agent commands the field-free point; the robot is pulled toward it), the same
target (-2, -5, 10) cm, the same 3-10 cm start distances, the same 2 cm success test, 400-step episodes, and the SAME reward
code for all seven rewards (sparse, dense, pbrs, waypoint, shell, well, rings) inherited from experiment8_env.py.

The only difference is the dimension: the robot is kept in the horizontal plane through the target (z = 10 cm) and the agent
controls only the x and y focus-field channels (2-D action). Start points are sampled on a ring of radius 3-10 cm around the
target in that plane (never outside the workspace). The 14-D observation keeps its layout; its z entries stay constant.
"""
from __future__ import annotations

import mujoco
import numpy as np
from gymnasium import spaces

from experiment8_env import Experiment8Env
from mpi3d_focus_env import FIELD_CENTER, WORKSPACE, MPI3DBookEnv


class Experiment9Env(Experiment8Env):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        # base reset: seeds the generator, resets MuJoCo, places the target marker (its 3-D start point is replaced below)
        MPI3DBookEnv.reset(self, seed=seed, options=options)
        rejected = 0
        for attempt in range(200):
            angle = self.rng.uniform(0.0, 2.0 * np.pi)
            dist = self.rng.uniform(self.spawn_min, self.spawn_max)
            sp = self._target + np.array([dist * np.cos(angle), dist * np.sin(angle), 0.0])
            if np.linalg.norm(sp - FIELD_CENTER) <= WORKSPACE:
                break
            rejected += 1
        else:
            raise RuntimeError("Could not sample a valid in-workspace planar start after 200 attempts")
        self.data.qpos[[self.qx, self.qy, self.qz]] = sp
        self.data.qvel[:] = 0
        self.ffp = self._clip_ffp(sp)
        self.data.qpos[[self.fx, self.fy, self.fz]] = self.ffp
        mujoco.mj_forward(self.model, self.data)
        self.prev_dist = float(np.linalg.norm(self._target - sp))
        self.prev_action = np.zeros(3)
        self.u_rx = 0.0
        self.steps = 0
        self._init_episode(self._pos())
        return self._obs(), {"spawn_rejections": rejected}

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(-1)[:2]
        return super().step(np.array([a[0], a[1], 0.0], dtype=np.float32))
