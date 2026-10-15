"""Reward variants for Experiment 3 of the MPI steering thesis.

The MuJoCo dynamics are inherited unchanged from ``mpi3d_focus_env``. Only
the scalar reward is changed, which keeps the comparison fair:

    sparse : terminal success signal only
    dense  : continuous negative distance signal
    pbrs   : potential-based progress shaping

Constraint penalties belong to the later ablation experiment.
"""

from __future__ import annotations

import numpy as np

from mpi3d_focus_env import FIELD_CENTER, GAMMA, WORKSPACE, MPI3DBookEnv


class Experiment3Env(MPI3DBookEnv):
    """Book-based focus-field environment with a selectable task reward."""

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
        """Sample requested shell distances while rejecting invalid starts.

        With the new target at y=-5 cm and a 3-10 cm shell, some random
        points would lie outside the 10 cm workspace. Those points are
        resampled so an immediate workspace violation is not confused with a
        reward failure.
        """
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
        # The parent step performs exactly the same MuJoCo dynamics for every
        # reward variant. We replace only its scalar reward after the transition.
        previous_distance = float(self.prev_dist)
        observation, parent_reward, terminated, truncated, info = super().step(action)

        distance = float(info["dist"])
        previous_normalized = previous_distance / WORKSPACE
        normalized = distance / WORKSPACE
        success = bool(info.get("success", False))
        out_of_bounds = bool(info.get("oob", False))

        if self.reward_type == "sparse":
            # Pure terminal task signal. The OOB penalty avoids treating an
            # unsafe workspace exit as a neutral outcome.
            reward = 1.0 if success else 0.0
        elif self.reward_type == "dense":
            # Continuous distance feedback; the normalisation keeps the scale
            # comparable across workspace sizes.
            reward = -float(np.clip(normalized, 0.0, 1.0))
            if success:
                reward += 1.0
        else:  # pbrs
            # r_PBRS = gamma*Phi(s') - Phi(s), Phi(s) = -d(s, goal).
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
