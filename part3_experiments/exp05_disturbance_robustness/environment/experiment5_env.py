"""Experiment 5 disturbance wrapper for the book-based MuJoCo MPI task.

The underlying environment is unchanged.  This wrapper tests robustness by
injecting four independently configurable effects:

* Gaussian sensor noise in the 14-D observation;
* Gaussian actuator noise in the normalized focus/FFP command;
* a fixed one-episode actuator bias (calibration error);
* an integer command delay.

The reward and success test still use the true MuJoCo state, as they would in
simulation.  Only what the policy observes and the command actually applied
to the field model are disturbed.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from mpi3d_focus_env import MPI3DBookEnv


class Experiment5Env(MPI3DBookEnv):
    def __init__(
        self,
        *args,
        obs_noise_cm: float = 0.0,
        action_noise_std: float = 0.0,
        action_delay_steps: int = 0,
        action_bias_std: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.set_disturbance_profile(
            obs_noise_cm=obs_noise_cm,
            action_noise_std=action_noise_std,
            action_delay_steps=action_delay_steps,
            action_bias_std=action_bias_std,
        )
        self._action_queue: deque[np.ndarray] = deque()
        self._episode_bias = np.zeros(3, dtype=np.float32)

    def set_disturbance_profile(
        self,
        *,
        obs_noise_cm: float,
        action_noise_std: float,
        action_delay_steps: int,
        action_bias_std: float,
    ) -> None:
        self.obs_noise_cm = max(0.0, float(obs_noise_cm))
        self.action_noise_std = max(0.0, float(action_noise_std))
        self.action_delay_steps = max(0, int(action_delay_steps))
        self.action_bias_std = max(0.0, float(action_bias_std))

    def _obs(self):
        obs = super()._obs().astype(np.float32, copy=True)
        if self.obs_noise_cm <= 0.0:
            return obs

        sigma = self.obs_noise_cm / 100.0
        # Position, FFP and target-vector components are metre-valued.  The
        # velocity measurement is scaled separately to avoid unrealistically
        # large velocity noise while keeping the noise visible to the policy.
        obs[:3] += self.rng.normal(0.0, sigma, size=3)
        obs[3:6] += self.rng.normal(0.0, sigma * 4.0, size=3)
        obs[6:9] += self.rng.normal(0.0, sigma, size=3)
        obs[9:12] += self.rng.normal(0.0, sigma, size=3)
        obs[12] = max(0.0, float(obs[12] + self.rng.normal(0.0, sigma)))
        obs[13] = float(np.clip(obs[13] + self.rng.normal(0.0, 0.03), 0.0, 1.0))
        return obs

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._action_queue.clear()
        if self.action_delay_steps:
            for _ in range(self.action_delay_steps):
                self._action_queue.append(np.zeros(3, dtype=np.float32))
        self._episode_bias = np.zeros(3, dtype=np.float32)
        if self.action_bias_std > 0.0:
            self._episode_bias = np.clip(
                self.rng.normal(0.0, self.action_bias_std, size=3), -0.25, 0.25
            ).astype(np.float32)
        return obs, info

    def step(self, action):
        requested = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.action_delay_steps:
            self._action_queue.append(requested.copy())
            applied = self._action_queue.popleft()
        else:
            applied = requested
        if self.action_noise_std > 0.0:
            applied = applied + self.rng.normal(
                0.0, self.action_noise_std, size=3
            ).astype(np.float32)
        applied = np.clip(applied + self._episode_bias, -1.0, 1.0)
        obs, reward, terminated, truncated, info = super().step(applied)
        info = dict(info)
        info["requested_action"] = requested.copy()
        info["applied_action"] = applied.copy()
        info["disturbance_obs_noise_cm"] = self.obs_noise_cm
        info["disturbance_action_noise_std"] = self.action_noise_std
        info["disturbance_action_delay_steps"] = self.action_delay_steps
        info["disturbance_action_bias_std"] = self.action_bias_std
        return obs, reward, terminated, truncated, info

