from __future__ import annotations

import numpy as np

from mpi3d_focus_env import FIELD_CENTER, GAMMA, WORKSPACE, MPI3DBookEnv


class Experiment8Env(MPI3DBookEnv):
    VALID_REWARDS = ("sparse", "dense", "pbrs", "waypoint", "shell", "well", "rings")

    WP_SPACING = 0.02
    WP_RADIUS = 0.01
    WP_BONUS = 3.0 / 50.0
    SHELL_RADII = (0.05, 0.03)
    SHELL_BONUS = (5.0 / 50.0, 10.0 / 50.0)
    TIME_PENALTY = 0.01 / 50.0
    WELL_W = 0.005
    WELL_EPS = 0.05
    RING_RADII = (0.02, 0.01, 0.005)
    RING_BONUS = (5.0 / 50.0, 20.0 / 50.0, 40.0 / 50.0)
    HOLD_RADIUS = 0.01
    HOLD_STEPS = 15
    HOLD_CREDIT = 0.01

    def __init__(self, *args, reward_type: str = "dense", **kwargs):
        reward_type = reward_type.lower().strip()
        if reward_type not in self.VALID_REWARDS:
            raise ValueError(f"reward_type must be one of {self.VALID_REWARDS}, got {reward_type!r}")
        super().__init__(*args, **kwargs)
        self.reward_type = reward_type
        self._waypoints = []
        self._wp_index = 0
        self._wp_prev = 0.0
        self._shell_done = [False, False]
        self._ring_done = [False, False, False]
        self._hold = 0
        self._reached_target = False

    def reset(self, *, seed=None, options=None):
        rejected = 0
        for attempt in range(200):
            observation, info = super().reset(seed=seed if attempt == 0 else None, options=options)
            if np.linalg.norm(self._pos() - FIELD_CENTER) <= WORKSPACE:
                break
            rejected += 1
        else:
            raise RuntimeError("Could not sample a valid in-workspace start after 200 attempts")
        info = dict(info)
        info["spawn_rejections"] = rejected
        self._init_episode(self._pos())
        return observation, info

    def _init_episode(self, pos):
        target = self._target
        d0 = float(np.linalg.norm(target - pos))
        self._reached_target = False
        self._hold = 0
        self._shell_done = [d0 <= r for r in self.SHELL_RADII]
        self._ring_done = [d0 <= r for r in self.RING_RADII]
        vec = target - pos
        length = float(np.linalg.norm(vec))
        wps = []
        if length > 1e-9:
            unit = vec / length
            k = 1
            while k * self.WP_SPACING < length - 0.02:
                wps.append(pos + unit * (k * self.WP_SPACING))
                k += 1
        wps.append(target.copy())
        self._waypoints = wps
        self._wp_index = 0
        self._wp_prev = float(np.linalg.norm(wps[0] - pos))

    def step(self, action):
        prev_distance = float(self.prev_dist)
        observation, _parent_reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        dist = float(info["dist"])
        oob = bool(info.get("oob", False))
        success = bool(info.get("success", False))
        dn, dn_prev = dist / WORKSPACE, prev_distance / WORKSPACE
        rt = self.reward_type

        if rt == "sparse":
            reward = 1.0 if success else 0.0
        elif rt == "dense":
            reward = -float(np.clip(dn, 0.0, 1.0)) + (1.0 if success else 0.0)
        elif rt == "pbrs":
            reward = (dn_prev - GAMMA * dn) + (1.0 if success else 0.0)
        elif rt == "waypoint":
            pos = self._pos()
            wp = self._waypoints[self._wp_index]
            d_wp = float(np.linalg.norm(wp - pos))
            reward = (self._wp_prev - d_wp) / WORKSPACE
            self._wp_prev = d_wp
            if self._wp_index < len(self._waypoints) - 1 and d_wp < self.WP_RADIUS:
                reward += self.WP_BONUS
                self._wp_index += 1
                self._wp_prev = float(np.linalg.norm(self._waypoints[self._wp_index] - pos))
            if success:
                reward += 1.0
        elif rt == "shell":
            reward = -float(np.clip(dn, 0.0, 1.0)) - self.TIME_PENALTY
            for i, radius in enumerate(self.SHELL_RADII):
                if not self._shell_done[i] and dist <= radius:
                    self._shell_done[i] = True
                    reward += self.SHELL_BONUS[i]
            if success:
                reward += 1.0
        elif rt == "well":
            reward = -float(np.clip(dn, 0.0, 1.0)) + self.WELL_W / (dn + self.WELL_EPS)
            if success:
                reward += 1.0
        else:
            reward = dn_prev - GAMMA * dn
            for i, radius in enumerate(self.RING_RADII):
                if not self._ring_done[i] and dist <= radius:
                    self._ring_done[i] = True
                    reward += self.RING_BONUS[i]
            if dist <= self.HOLD_RADIUS:
                self._hold += 1
                reward += self.HOLD_CREDIT
            else:
                self._hold = 0
            held = self._hold >= self.HOLD_STEPS
            if held:
                reward += 1.0
            terminated = bool(held or oob)
            truncated = bool((not terminated) and self.steps >= self.max_steps)
            self._reached_target = self._reached_target or success
            info["precision"] = bool(held)
            info["success"] = bool(self._reached_target)

        if oob:
            reward -= 1.0
        info["reward_type"] = rt
        return observation, float(reward), terminated, truncated, info
