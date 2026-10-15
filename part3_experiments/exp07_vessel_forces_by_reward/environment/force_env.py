"""Book-based focus-field environment with optional vessel-force terms.

The original analytical MPI dynamics are preserved.  The additional terms
are explicit, configurable applied forces so their individual effects can be
measured:

  F_blood = 6*pi*eta*r*(u_blood - v) + V*grad(p)
  F_gravity = m*a_eff
  F_rough = -mu*N*tanh(|v|/v_eps) * v/|v|

Here ``a_eff`` is the net particle acceleration after buoyancy.  It is not
automatically set to 9.81 m/s^2 because a magnetic particle in blood may have
near-neutral buoyancy.  All values are command-line parameters in the runner.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
# make the shared modules in <repo>/environment importable (added for the repository layout)
_ENV = _Path(__file__).resolve().parent
_sys.path.insert(0, str(_ENV))

import numpy as np
import mujoco

from mpi3d_focus_env import (
    A_MAX,
    ETA,
    FFP_SMOOTH,
    FIELD_CENTER,
    FOCUS_REACH_AXIS,
    GRAD,
    K_PULL,
    MASS,
    MU0,
    SPHERE_R,
    WORKSPACE,
    MPI3DBookEnv,
)


class ForceMPI3DEnv(MPI3DBookEnv):
    """MPI3DBookEnv plus configurable blood, gravity and roughness forces."""

    def __init__(
        self,
        *args,
        reward_type="pbrs",
        blood_velocity_m_s=(0.0, 0.0, 0.0),
        pressure_gradient_pa_m=(0.0, 0.0, 0.0),
        effective_gravity_m_s2=0.0,
        roughness_mu=0.0,
        roughness_normal_force_n=0.01,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if reward_type not in {"dense", "sparse", "pbrs"}:
            raise ValueError("reward_type must be 'dense', 'sparse' or 'pbrs'")
        self.reward_type = str(reward_type)
        self.blood_velocity = np.asarray(blood_velocity_m_s, dtype=float)
        self.pressure_gradient = np.asarray(pressure_gradient_pa_m, dtype=float)
        self.effective_gravity = float(effective_gravity_m_s2)
        self.roughness_mu = max(0.0, float(roughness_mu))
        self.roughness_normal_force = max(0.0, float(roughness_normal_force_n))
        self.sphere_volume = 4.0 / 3.0 * np.pi * SPHERE_R**3
        self._last_forces = {}

    def set_reward_type(self, reward_type):
        if reward_type not in {"dense", "sparse", "pbrs"}:
            raise ValueError("reward_type must be 'dense', 'sparse' or 'pbrs'")
        self.reward_type = str(reward_type)

    def _reward(self, action, dist, vel, success, oob):
        """Return the selected task reward while keeping force physics identical."""
        if self.reward_type == "sparse":
            reward = 0.0
        elif self.reward_type == "dense":
            reward = 20.0 * (self.prev_dist - dist) - 0.01 * float(action @ action)
            if dist < 0.015:
                reward -= 0.05 * float(vel @ vel)
        else:  # PBRS, gamma = 0.99
            reward = 20.0 * (self.prev_dist - 0.99 * dist) - 0.01 * float(action @ action)
            if dist < 0.015:
                reward -= 0.05 * float(vel @ vel)

        if success:
            reward += 51.0
        if oob:
            reward -= 50.0
        return float(reward)

    def set_force_profile(
        self,
        *,
        blood_velocity_m_s=(0.0, 0.0, 0.0),
        pressure_gradient_pa_m=(0.0, 0.0, 0.0),
        effective_gravity_m_s2=0.0,
        roughness_mu=0.0,
        roughness_normal_force_n=0.01,
    ):
        self.blood_velocity = np.asarray(blood_velocity_m_s, dtype=float)
        self.pressure_gradient = np.asarray(pressure_gradient_pa_m, dtype=float)
        self.effective_gravity = float(effective_gravity_m_s2)
        self.roughness_mu = max(0.0, float(roughness_mu))
        self.roughness_normal_force = max(0.0, float(roughness_normal_force_n))

    def _force_components(self, pos, vel):
        # Existing book-based magnetic restoring force.
        d = pos - self.ffp
        g_b2 = 2.0 * (GRAD**2) * d
        k_phys = K_PULL / (2.0 * np.mean(GRAD**2))
        f_magnetic = -0.5 * k_phys * g_b2

        # Existing Stokes resistance plus optional imposed blood-flow velocity.
        drag_scale = 6.0 * np.pi * ETA * SPHERE_R
        f_stokes = -drag_scale * vel
        f_blood_drag = drag_scale * (self.blood_velocity - vel) - f_stokes
        f_pressure = self.sphere_volume * self.pressure_gradient
        f_blood = f_blood_drag + f_pressure

        f_gravity = np.array([0.0, 0.0, -MASS * self.effective_gravity])

        speed = float(np.linalg.norm(vel))
        if speed < 1e-9 or self.roughness_mu <= 0.0:
            f_rough = np.zeros(3)
        else:
            f_cap = self.roughness_mu * self.roughness_normal_force
            f_rough = -f_cap * np.tanh(speed / 1e-4) * vel / speed

        return {
            "magnetic": f_magnetic,
            "stokes": f_stokes,
            "blood_drag_pressure": f_blood,
            "pressure_only": f_pressure,
            "gravity": f_gravity,
            "roughness": f_rough,
        }

    def step(self, action):
        action = np.clip(action, -1, 1).astype(np.float32)
        ffp_cmd = FIELD_CENTER + action * FOCUS_REACH_AXIS
        self.ffp = FFP_SMOOTH * self.ffp + (1 - FFP_SMOOTH) * ffp_cmd
        self.ffp = self._clip_ffp(self.ffp)
        self.data.qpos[[self.fx, self.fy, self.fz]] = self.ffp

        accum = {k: np.zeros(3) for k in ["magnetic", "stokes", "blood_drag_pressure", "pressure_only", "gravity", "roughness"]}
        for _ in range(self.frame_skip):
            pos = self._pos()
            vel = self._vel()
            parts = self._force_components(pos, vel)
            for key, value in parts.items():
                accum[key] += value
            # Do not double-count Stokes: blood_drag_pressure is the optional
            # blood contribution, while stokes is the original resistance.
            force = parts["magnetic"] + parts["stokes"] + parts["blood_drag_pressure"] + parts["gravity"] + parts["roughness"]
            force_cap = MASS * A_MAX
            norm = np.linalg.norm(force)
            if norm > force_cap:
                force = force * (force_cap / norm)
            self.data.qfrc_applied[[self.qx, self.qy, self.qz]] = force
            mujoco.mj_step(self.model, self.data)
        self.data.qfrc_applied[:] = 0
        self.steps += 1

        pos = self._pos()
        vel = self._vel()
        dist = float(np.linalg.norm(self._target - pos))
        self.u_rx = self._u_rx(pos)
        success = dist < self.success_thresh
        oob = np.linalg.norm(pos - FIELD_CENTER) > WORKSPACE
        reward = self._reward(action, dist, vel, success, oob)
        terminated = bool(success or oob)
        truncated = bool(not terminated and self.steps >= self.max_steps)
        self.prev_dist = dist
        self.prev_action = action

        self._last_forces = {k: v / self.frame_skip for k, v in accum.items()}
        info = {
            "dist": dist,
            "success": bool(success),
            "oob": bool(oob),
            "precision": bool(dist < 0.005),
            "ffp": self.ffp.copy(),
            "focus_field_t": (-GRAD * (self.ffp - FIELD_CENTER)).copy(),
            "force_magnetic_n": float(np.linalg.norm(self._last_forces["magnetic"])),
            "force_stokes_n": float(np.linalg.norm(self._last_forces["stokes"])),
            "force_blood_n": float(np.linalg.norm(self._last_forces["blood_drag_pressure"])),
            "force_pressure_n": float(np.linalg.norm(self._last_forces["pressure_only"])),
            "force_gravity_n": float(np.linalg.norm(self._last_forces["gravity"])),
            "force_roughness_n": float(np.linalg.norm(self._last_forces["roughness"])),
            "force_total_n": float(np.linalg.norm(
                self._last_forces["magnetic"]
                + self._last_forces["stokes"]
                + self._last_forces["blood_drag_pressure"]
                + self._last_forces["gravity"]
                + self._last_forces["roughness"]
            )),
            "reward_type": self.reward_type,
        }
        return self._obs(), float(reward), terminated, truncated, info
