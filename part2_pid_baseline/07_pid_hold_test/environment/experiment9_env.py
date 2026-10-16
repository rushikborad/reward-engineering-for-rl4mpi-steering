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
