"""Book-based focus-field environment with optional vessel-force terms
(FIXED: adds the same in-workspace spawn-rejection used by Experiments 1-3
and the corrected Experiment 5).

The original analytical MPI dynamics are preserved.  The additional terms
are explicit, configurable applied forces so their individual effects can be
measured:

  F_blood = 6*pi*eta*r*(u_blood - v) + V*grad(p)
  F_gravity = m*a_eff
  F_rough = -mu*N*tanh(|v|/v_eps) * v/|v|

Here ``a_eff`` is the net particle acceleration after buoyancy.  It is not
automatically set to 9.81 m/s^2 because a magnetic particle in blood may have
near-neutral buoyancy.  All values are command-line parameters in the runner.

BUG FIX (this version): the original ForceMPI3DEnv did not override reset(),
so it inherited MPI3DBookEnv.reset() directly, which does not check whether
the sampled spawn point lies inside WORKSPACE. With target (-2,-3,10) cm,
sitting ~3.6 cm from FIELD_CENTER, and a 3-10 cm spawn shell around that
target, ~16% of spawns land beyond the 10 cm workspace radius and terminate
out-of-bounds on step 0/1, before any disturbance force can even act. This
constant, profile-independent failure rate was masking any real effect of
the blood/gravity/roughness forces on the previous run's results. This file
adds the same spawn-rejection guard already used in Experiments 1-3 and the
corrected Experiment 5.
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
        blood_velocity_m_s=(0.0, 0.0, 0.0),
        pressure_gradient_pa_m=(0.0, 0.0, 0.0),
        effective_gravity_m_s2=0.0,
        roughness_mu=0.0,
        roughness_normal_force_n=0.01,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.blood_velocity = np.asarray(blood_velocity_m_s, dtype=float)
        self.pressure_gradient = np.asarray(pressure_gradient_pa_m, dtype=float)
        self.effective_gravity = float(effective_gravity_m_s2)
        self.roughness_mu = max(0.0, float(roughness_mu))
        self.roughness_normal_force = max(0.0, float(roughness_normal_force_n))
        self.sphere_volume = 4.0 / 3.0 * np.pi * SPHERE_R**3
        self._last_forces = {}

    def reset(self, *, seed=None, options=None):
        # FIX: reject spawn points outside the workspace, exactly as
        # Experiment1Env / Experiment2Env / Experiment3Env / the corrected
        # Experiment5Env already do. Without this, ~16% of episodes at this
        # target/spawn-shell combination begin already out-of-bounds and
        # terminate almost immediately, independent of any force profile.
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
        raise RuntimeError(
            "Could not sample a valid in-workspace start after 200 attempts"
        )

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
        progress = self.prev_dist - 0.99 * dist
        reward = 20.0 * progress - 0.01 * float(action @ action)
        if dist < 0.015:
            reward -= 0.05 * float(vel @ vel)
        success = dist < self.success_thresh
        oob = np.linalg.norm(pos - FIELD_CENTER) > WORKSPACE
        if success:
            reward += 51.0
        if oob:
            reward -= 50.0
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
        }
        return self._obs(), float(reward), terminated, truncated, info
