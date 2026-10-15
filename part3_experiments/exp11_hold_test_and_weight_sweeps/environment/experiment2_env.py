"""Constraint-reward ablation environment for thesis Experiment 2.

Experiment 2 starts from the best Experiment 1 task signal (dense distance)
and changes only constraint penalties.  The MuJoCo dynamics, target, spawn
distribution, action space and success test remain those of the book-based
focus-field environment.

Cases:
    task    dense task reward only
    control dense task reward + control-magnitude penalty
    smooth  dense task reward + action-slew penalty
    fov     dense task reward + soft field-of-view penalty
    all     dense task reward + all three penalties

The action is a normalized focus-field command in [-1, 1].  It is therefore
reported both as a normalized control proxy and as an equivalent focus-field
magnitude in mT.  These are not calibrated coil currents.
"""

from __future__ import annotations

import numpy as np

from mpi3d_focus_env import FIELD_CENTER, WORKSPACE, MPI3DBookEnv


class Experiment2Env(MPI3DBookEnv):
    """Book-based focus-field environment with selectable constraints."""

    VALID_CASES = ("task", "control", "smooth", "fov", "all")

    def __init__(
        self,
        *args,
        constraint_case: str = "task",
        control_weight: float = 0.02,
        smooth_weight: float = 0.01,
        fov_weight: float = 2.0,
        fov_start: float = 0.80,
        fov_oob_penalty: float = 1.0,
        **kwargs,
    ):
        case = constraint_case.lower().strip()
        if case not in self.VALID_CASES:
            raise ValueError(
                f"constraint_case must be one of {self.VALID_CASES}, got {case!r}"
            )
        super().__init__(*args, **kwargs)
        self.constraint_case = case
        self.control_weight = float(control_weight)
        self.smooth_weight = float(smooth_weight)
        self.fov_weight = float(fov_weight)
        self.fov_start = float(np.clip(fov_start, 0.0, 1.0))
        self.fov_oob_penalty = float(fov_oob_penalty)

    def reset(self, *, seed=None, options=None):
        """Sample a shell point and reject starts outside the spherical FOV."""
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
        previous_action = np.asarray(self.prev_action, dtype=np.float32).copy()
        action = np.clip(action, -1.0, 1.0).astype(np.float32)

        observation, _parent_reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        distance = float(info["dist"])
        normalized_distance = float(np.clip(distance / WORKSPACE, 0.0, 1.0))
        success = bool(info.get("success", False))
        out_of_bounds = bool(info.get("oob", False))

        control_l2_sq = float(action @ action)
        delta_action = action - previous_action
        delta_action_l2_sq = float(delta_action @ delta_action)
        focus_field_norm_mt = float(np.linalg.norm(info["focus_field_t"]) * 1000.0)
        fov_radius = float(np.linalg.norm(self._pos() - FIELD_CENTER))
        fov_fraction = fov_radius / WORKSPACE
        boundary_excess = max(0.0, fov_fraction - self.fov_start)

        # Dense task signal is kept identical in every ablation case.
        reward = -normalized_distance
        if success:
            reward += 1.0

        use_control = self.constraint_case in ("control", "all")
        use_smooth = self.constraint_case in ("smooth", "all")
        use_fov = self.constraint_case in ("fov", "all")

        control_penalty = self.control_weight * control_l2_sq if use_control else 0.0
        smooth_penalty = self.smooth_weight * delta_action_l2_sq if use_smooth else 0.0
        fov_penalty = self.fov_weight * boundary_excess**2 if use_fov else 0.0
        if use_fov and out_of_bounds:
            fov_penalty += self.fov_oob_penalty

        reward -= control_penalty + smooth_penalty + fov_penalty

        info.update(
            {
                "constraint_case": self.constraint_case,
                "task_reward": float(-normalized_distance + (1.0 if success else 0.0)),
                "control_penalty": float(control_penalty),
                "smooth_penalty": float(smooth_penalty),
                "fov_penalty": float(fov_penalty),
                "control_l2": float(np.linalg.norm(action)),
                "control_l2_sq": control_l2_sq,
                "control_max_abs": float(np.max(np.abs(action))),
                "delta_action_l2": float(np.linalg.norm(delta_action)),
                "delta_action_l2_sq": delta_action_l2_sq,
                "focus_field_norm_mt": focus_field_norm_mt,
                "fov_radius_m": fov_radius,
                "fov_fraction": fov_fraction,
                "fov_violation": int(out_of_bounds),
                "tracking_error_m": distance,
            }
        )
        return observation, float(reward), terminated, truncated, info

