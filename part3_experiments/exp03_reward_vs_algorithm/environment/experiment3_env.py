from __future__ import annotations

import numpy as np

from mpi3d_focus_env import FIELD_CENTER, GAMMA, WORKSPACE, MPI3DBookEnv


class Experiment3Env(MPI3DBookEnv):
    VALID_REWARDS = ("sparse", "dense", "pbrs")

    def __init__(self, *args, reward_type: str = "pbrs", **kwargs):
        reward_type = reward_type.lower().strip()
        if reward_type not in self.VALID_REWARDS:
            raise ValueError(
                f"reward_type must be one of {self.VALID_REWARDS}, got {reward_type!r}"
            )
        super().__init__(*args, **kwargs)
        self.reward_type = reward_type

    def reset(self, *, seed=None, options=None):
        rejected = 0
        for attempt in range(200):
            observation, info = super().reset(
                seed=seed if attempt == 0 else None, options=options
            )
            if np.linalg.norm(self._pos() - FIELD_CENTER) <= WORKSPACE:
                info = dict(info)
                info["spawn_rejections"] = rejected
                return observation, info
            rejected += 1
        raise RuntimeError("Could not sample a valid in-workspace start after 200 attempts")

    def step(self, action):
        previous_distance = float(self.prev_dist)
        observation, parent_reward, terminated, truncated, info = super().step(action)

        distance = float(info["dist"])
        previous_normalized = previous_distance / WORKSPACE
        normalized = distance / WORKSPACE
        success = bool(info.get("success", False))
        out_of_bounds = bool(info.get("oob", False))

        if self.reward_type == "sparse":
            reward = 1.0 if success else 0.0
        elif self.reward_type == "dense":
            reward = -float(np.clip(normalized, 0.0, 1.0))
            if success:
                reward += 1.0
        else:
            reward = previous_normalized - GAMMA * normalized
            if success:
                reward += 1.0

        if out_of_bounds:
            reward -= 1.0

        info = dict(info)
        info.update(
            {
                "reward_type": self.reward_type,
                "reward_parent": float(parent_reward),
                "distance_normalized": float(np.clip(normalized, 0.0, 1.0)),
            }
        )
        return observation, float(reward), terminated, truncated, info
