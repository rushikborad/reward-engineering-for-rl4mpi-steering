"""Experiment 8 — the remaining reward designs, in the SAME environment as Experiments 1-3.

Everything physical (MuJoCo model, focus-field dynamics, 14-D observation,
action space, workspace, target, spawn shell, 2 cm success test) is inherited
unchanged from ``mpi3d_focus_env.MPI3DBookEnv`` so results are directly
comparable with the sparse / dense / PBRS runs of Experiments 1 and 3.

Only the scalar reward differs. The three Experiment 1/3 rewards are copied
verbatim so this one environment can reproduce them; four reward designs from
the earlier 2D / early-3D / full-physics work are added, rescaled to the same
magnitude as the Experiment 1 rewards (terminal success = +1, boundary exit = -1,
per-step terms normalised by the workspace radius):

  waypoint : checkpoints every 2 cm on the spawn->target line, progress toward the
             CURRENT checkpoint, one-time bonus per checkpoint (Meeting 7: +3 of +50)
  shell    : dense distance + one-time bonuses crossing the 5 cm and 3 cm rings
             (Meeting 4: +5 / +10 of +50) and a small time penalty (-0.01 of 50)
  well     : dense distance + a steep close-range pull  W / (distance + small)
             (Meeting 4). The exact W and 'small' were not recorded, so W and the
             offset below are a reconstruction and are reported as such.
  rings    : PBRS + one-time ring bonuses at 2 / 1 / 0.5 cm (Meeting 7: +5 / +20 / +40
             of +50), a per-step hold credit inside 1 cm, and success = holding inside
             1 cm for 15 consecutive steps. 'success' reported to the trainer means
             "reached the 2 cm target at least once" so it is comparable with every
             other reward; the 1 cm hold is reported as info['precision'].

The observation does NOT contain waypoint or ring information, so every reward
is learned from the same 14-D observation as in Experiments 1 and 3.
"""

from __future__ import annotations

import numpy as np

from mpi3d_focus_env import FIELD_CENTER, GAMMA, WORKSPACE, MPI3DBookEnv


class Experiment8Env(MPI3DBookEnv):
    VALID_REWARDS = ("sparse", "dense", "pbrs", "waypoint", "shell", "well", "rings")

    # --- scales (terminal success = 1.0, i.e. the old +50) -------------------
    WP_SPACING = 0.02          # 2 cm between checkpoints
    WP_RADIUS = 0.01           # checkpoint counts as reached inside 1 cm
    WP_BONUS = 3.0 / 50.0      # +3 of +50
    SHELL_RADII = (0.05, 0.03)             # 5 cm, 3 cm (2 cm is the success radius itself)
    SHELL_BONUS = (5.0 / 50.0, 10.0 / 50.0)
    TIME_PENALTY = 0.01 / 50.0
    WELL_W = 0.005             # reconstruction (see module docstring)
    WELL_EPS = 0.05            # reconstruction, in workspace-normalised distance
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

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        """Same spawn-rejection loop as Experiments 1-3: never start outside the workspace."""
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
        # checkpoints every 2 cm on the straight spawn->target line (only those outside the 2 cm success zone)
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

    # ------------------------------------------------------------------- step
    def step(self, action):
        prev_distance = float(self.prev_dist)
        observation, _parent_reward, terminated, truncated, info = super().step(action)
        info = dict(info)
        dist = float(info["dist"])
        oob = bool(info.get("oob", False))
        success = bool(info.get("success", False))      # parent: closer than the 2 cm success threshold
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
        else:  # rings (precision mode)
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
            # the episode no longer ends at the 2 cm threshold: it ends on a 15-step hold inside 1 cm
            terminated = bool(held or oob)
            truncated = bool((not terminated) and self.steps >= self.max_steps)
            self._reached_target = self._reached_target or success
            info["precision"] = bool(held)
            info["success"] = bool(self._reached_target)   # 'reached 2 cm at least once' (comparable)

        if oob:
            reward -= 1.0
        info["reward_type"] = rt
        return observation, float(reward), terminated, truncated, info
