"""
reward tuning — Hyperparameter Fitting for Reward Constants
=====================================================
From "What's Next" (Thesis meeting 3, 30-06-2026):

    The 5 reward coefficients (x10, x0.02, x0.01, x0.002, +/-50) were chosen
    manually. Run a systematic sweep (grid search or Optuna) to find values
    that further improve convergence speed and final success rate.

Changes requested on top of the original easy.py:
  1. FIXED START: the yellow sphere (microrobot) always spawns at world (0, 0)
     -> no more random ring-spawn near the target.
  2. EXACT FINISH: success now means the yellow sphere sits EXACTLY on the
     green target. Implemented as:
        - a very tight positional threshold (default 5 mm, was 20 mm), AND
        - the sphere must be nearly at rest (|v| < SETTLE_VEL) so it has
          truly *stopped* on the target, not just flown through it.
     On success the sphere is snapped to the exact target coordinates so the
     final rendered frame shows yellow perfectly centered on green.

Critic fixes from reward tuning (this meeting) are kept:
     reward / 50 rescale, vf_coef = 0.7, clip_range_vf = 0.2, 100K default.

Usage
-----
  # Optuna sweep over the 5 reward constants (recommended):
  python reward_tuning_2d.py --tune --n_trials 30 --trial_timesteps 40000

  # Simple grid search fallback (no optuna needed):
  python reward_tuning_2d.py --grid --trial_timesteps 40000

  # Final training with the best (or default) constants:
  python reward_tuning_2d.py --train --timesteps 100000 \
      --w_progress 10 --w_act 0.02 --w_smooth 0.01 --w_vel 0.002 --terminal 50

  # Watch the trained agent (yellow ends exactly on green):
  python reward_tuning_2d.py --play --load ppo_reward_tuning.zip
"""

import argparse
import json
import os
import time

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

MU0 = 4e-7 * np.pi
XML_PATH = str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy.xml")

Z_REF = 0.03

COIL_RADIUS = 0.08
N_SEGMENTS = 10

N_TURNS_SEL = 600
N_TURNS_DRV = 200

I_SEL_X = 300.0
I_SEL_Y = 300.0
I_SEL_Z = 300.0

PARTICLE_RADIUS = 0.02
CHI = 5.0
ETA = 0.001
A_MAX = 50.0

DT = 0.002
ITERATIONS = 200

FFP_XY_CLIP = 0.30
FFP_SMOOTH_ALPHA = 0.85
FFP_JAC_EPS = 2e-3

RX_RADIUS = 0.12
N_TURNS_RX = 200
RX_AXIS = np.array([0.0, 0.0, 1.0], dtype=float)

M_SAT = 1.0e-6
M_K = 25.0

MAZE_LIMIT = 0.17

# ---------------------------------------------------------------------------
# NEW (user request): fixed start + "exact" landing on the green target
# ---------------------------------------------------------------------------
START_XY_WORLD = np.array([0.0, 0.0], dtype=float)  # yellow sphere start
TARGET_THRESH = 0.005    # 5 mm  -> center of yellow on center of green
SETTLE_VEL = 0.01        # m/s   -> must be (almost) stopped on the target
SNAP_ON_SUCCESS = True   # place yellow EXACTLY on green in the final frame

# Default (manual) reward constants — the baseline being swept in reward tuning
DEFAULT_REWARD = dict(
    w_progress=10.0,
    w_act=0.02,
    w_smooth=0.01,
    w_vel=0.002,
    terminal=50.0,
)
REWARD_SCALE = 50.0  # reward tuning critic fix: divide the whole reward by 50


# ---------------------------------------------------------------------------
# Physics helpers (unchanged from easy.py)
# ---------------------------------------------------------------------------
def circular_coil_B(point, center, axis, radius, current, n_segments=N_SEGMENTS):
    point = np.asarray(point, dtype=float)
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)

    if abs(axis[2]) < 0.9:
        tmp = np.array([0.0, 0.0, 1.0])
    else:
        tmp = np.array([0.0, 1.0, 0.0])

    e1 = np.cross(axis, tmp)
    e1 /= (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(axis, e1)

    phis = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
    dphi = 2.0 * np.pi / n_segments

    B = np.zeros(3, dtype=float)
    pref = MU0 * current / (4.0 * np.pi)

    for phi in phis:
        r_curr = center + radius * (np.cos(phi) * e1 + np.sin(phi) * e2)
        r_next = center + radius * (np.cos(phi + dphi) * e1 + np.sin(phi + dphi) * e2)
        dl = r_next - r_curr
        r_vec = point - r_curr
        r_norm = np.linalg.norm(r_vec)
        if r_norm < 1e-6:
            continue
        B += pref * np.cross(dl, r_vec) / (r_norm ** 3)

    return B


def compute_B_total(point, data, site_ids, coil_axes, currents):
    B_total = np.zeros(3, dtype=float)
    for name, site_id in site_ids.items():
        I = float(currents.get(name, 0.0))
        if abs(I) < 1e-12:
            continue
        turns = N_TURNS_SEL if name.startswith("sel_") else N_TURNS_DRV
        I_eff = I * turns
        center = data.site_xpos[site_id].copy()
        axis = coil_axes[name]
        B_total += circular_coil_B(point, center, axis, COIL_RADIUS, I_eff)
    return B_total


def selection_only(currents):
    return {k: (v if k.startswith("sel_") else 0.0) for k, v in currents.items()}


def drive_only(currents):
    return {k: (v if k.startswith("drv_") else 0.0) for k, v in currents.items()}


def ffp_from_currents_xy(data, site_ids, coil_axes, currents, eps=FFP_JAC_EPS, z=Z_REF):
    cur_sel = selection_only(currents)
    cur_drv = drive_only(currents)

    B0_drv = compute_B_total(np.array([0.0, 0.0, z], float), data, site_ids, coil_axes, cur_drv)

    def Bsel_xy(x, y):
        return compute_B_total(np.array([x, y, z], float), data, site_ids, coil_axes, cur_sel)

    Bpx = Bsel_xy(+eps, 0.0)
    Bmx = Bsel_xy(-eps, 0.0)
    Bpy = Bsel_xy(0.0, +eps)
    Bmy = Bsel_xy(0.0, -eps)

    dBdx = (Bpx - Bmx) / (2.0 * eps)
    dBdy = (Bpy - Bmy) / (2.0 * eps)

    J = np.column_stack([dBdx, dBdy])
    JTJ = J.T @ J
    rhs = -(J.T @ B0_drv)

    reg = 1e-10 * np.eye(2)
    xy = np.linalg.solve(JTJ + reg, rhs)

    xy[0] = float(np.clip(xy[0], -FFP_XY_CLIP, FFP_XY_CLIP))
    xy[1] = float(np.clip(xy[1], -FFP_XY_CLIP, FFP_XY_CLIP))

    B_at = compute_B_total(np.array([xy[0], xy[1], z], float), data, site_ids, coil_axes, currents)
    return xy.astype(float), B_at


def grad_B2_3d(point, data, site_ids, coil_axes, currents, eps=2e-3):
    p = np.asarray(point, dtype=float)

    def B2(at):
        B = compute_B_total(at, data, site_ids, coil_axes, currents)
        return float(B @ B)

    g = np.zeros(3, dtype=float)
    for i in range(3):
        dp = np.zeros(3, dtype=float)
        dp[i] = eps
        g[i] = (B2(p + dp) - B2(p - dp)) / (2.0 * eps)
    return g


def compute_magnetic_force(ball_pos, ball_vel, mass, data, site_ids, coil_axes, currents):
    V = (4.0 / 3.0) * np.pi * (PARTICLE_RADIUS ** 3)
    Kphys = (CHI * V) / MU0
    gB2 = grad_B2_3d(ball_pos, data, site_ids, coil_axes, currents, eps=2e-3)
    F_mag = 0.5 * Kphys * gB2
    F_mag[2] = 0.0

    stokes_c = 6.0 * np.pi * ETA * PARTICLE_RADIUS
    F_drag = -stokes_c * ball_vel
    F_drag[2] = 0.0

    F = F_mag + F_drag
    F_max = mass * A_MAX
    n = float(np.linalg.norm(F))
    if n > F_max:
        F *= F_max / (n + 1e-12)
    return F, gB2


def magnetic_moment_from_B(B):
    Bn = float(np.linalg.norm(B))
    if Bn < 1e-12:
        return np.zeros(3, dtype=float)
    u = B / Bn
    mag = float(M_SAT * np.tanh(M_K * Bn))
    return mag * u


def rx_sensitivity_B(point, rx_center, rx_axis=RX_AXIS):
    I_eff = 1.0 * float(N_TURNS_RX)
    return circular_coil_B(point, rx_center, rx_axis, RX_RADIUS, I_eff)


# ---------------------------------------------------------------------------
# Environment (reward tuning version)
# ---------------------------------------------------------------------------
class MPIScannerEnvG2(gym.Env):
    """MPI steering env with fixed (0,0) start, exact-target success, and
    parametrised reward constants for the reward tuning hyperparameter sweep."""

    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    def __init__(self, render_mode="none", frame_skip=2, max_steps=500,
                 drive_current_max=240.0, reward_params=None,
                 target_thresh=TARGET_THRESH, settle_vel=SETTLE_VEL,
                 time_penalty=0.0):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.drive_current_max = float(drive_current_max)
        self.target_thresh = float(target_thresh)   # curriculum: 0.02 -> 0.01 -> 0.005
        self.settle_vel = float(settle_vel)         # set very large to disable
        self.time_penalty = float(time_penalty)     # per-step cost (pre /50 scale)

        rp = dict(DEFAULT_REWARD)
        if reward_params:
            rp.update(reward_params)
        self.w_progress = float(rp["w_progress"])
        self.w_act = float(rp["w_act"])
        self.w_smooth = float(rp["w_smooth"])
        self.w_vel = float(rp["w_vel"])
        self.terminal = float(rp["terminal"])

        self.model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        self.sphere_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.rx_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rx_ring")

        self.sphere_mass = float(self.model.body_mass[self.sphere_body_id])
        self.sphere_base_xy = self.model.body_pos[self.sphere_body_id][:2].copy()

        self.j_sx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_x")
        self.j_sy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_y")
        self.qadr_sx = int(self.model.jnt_qposadr[self.j_sx])
        self.qadr_sy = int(self.model.jnt_qposadr[self.j_sy])
        self.dof_sx = int(self.model.jnt_dofadr[self.j_sx])
        self.dof_sy = int(self.model.jnt_dofadr[self.j_sy])

        self.jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_x")
        self.jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_y")
        self.jz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_z")
        self.qadr_x = int(self.model.jnt_qposadr[self.jx])
        self.qadr_y = int(self.model.jnt_qposadr[self.jy])
        self.qadr_z = int(self.model.jnt_qposadr[self.jz])

        self.site_ids = {
            "sel_x_neg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "sel_x_neg_center"),
            "sel_x_pos": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "sel_x_pos_center"),
            "sel_y_neg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "sel_y_neg_center"),
            "sel_y_pos": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "sel_y_pos_center"),
            "sel_z_neg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "sel_z_neg_center"),
            "sel_z_pos": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "sel_z_pos_center"),
            "drv_x_neg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drv_x_neg_center"),
            "drv_x_pos": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drv_x_pos_center"),
            "drv_y_neg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drv_y_neg_center"),
            "drv_y_pos": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drv_y_pos_center"),
            "drv_z_neg": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drv_z_neg_center"),
            "drv_z_pos": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drv_z_pos_center"),
        }

        self.coil_axes = {
            "sel_x_neg": np.array([1.0, 0.0, 0.0]),
            "sel_x_pos": np.array([1.0, 0.0, 0.0]),
            "sel_y_neg": np.array([0.0, 1.0, 0.0]),
            "sel_y_pos": np.array([0.0, 1.0, 0.0]),
            "sel_z_neg": np.array([0.0, 0.0, 1.0]),
            "sel_z_pos": np.array([0.0, 0.0, 1.0]),
            "drv_x_neg": np.array([1.0, 0.0, 0.0]),
            "drv_x_pos": np.array([1.0, 0.0, 0.0]),
            "drv_y_neg": np.array([0.0, 1.0, 0.0]),
            "drv_y_pos": np.array([0.0, 1.0, 0.0]),
            "drv_z_neg": np.array([0.0, 0.0, 1.0]),
            "drv_z_pos": np.array([0.0, 0.0, 1.0]),
        }

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        obs_dim = 2 + 2 + 2 + 2 + 1 + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.viewer = None

        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.ffp_xy = np.zeros(2, dtype=float)
        self.ffp_vis = np.zeros(2, dtype=float)

        self.prev_flux = 0.0
        self.prev_t = 0.0
        self.u_rx = 0.0

        self.steps = 0
        self._target_xy = np.zeros(2, dtype=float)
        self._prev_dist = None
        self._prev_action = np.zeros(2, dtype=float)

        mujoco.mj_forward(self.model, self.data)

    # -- helpers -----------------------------------------------------------
    def _currents_from_action(self, action):
        ax = float(np.clip(action[0], -1.0, 1.0))
        ay = float(np.clip(action[1], -1.0, 1.0))
        self.I_drive_x = ax * self.drive_current_max
        self.I_drive_y = ay * self.drive_current_max

        return {
            "sel_x_neg": +I_SEL_X, "sel_x_pos": -I_SEL_X,
            "sel_y_neg": +I_SEL_Y, "sel_y_pos": -I_SEL_Y,
            "sel_z_neg": +I_SEL_Z, "sel_z_pos": -I_SEL_Z,
            "drv_x_neg": self.I_drive_x, "drv_x_pos": self.I_drive_x,
            "drv_y_neg": self.I_drive_y, "drv_y_pos": self.I_drive_y,
            "drv_z_neg": 0.0, "drv_z_pos": 0.0,
        }

    def _get_ball_state(self):
        p = self.data.xpos[self.sphere_body_id]
        vx = float(self.data.qvel[self.dof_sx])
        vy = float(self.data.qvel[self.dof_sy])
        return np.array([float(p[0]), float(p[1])], dtype=float), np.array([vx, vy], dtype=float)

    def _get_target_xy(self):
        p = self.data.xpos[self.target_body_id]
        return np.array([float(p[0]), float(p[1])], dtype=float)

    def _set_ball_world_xy(self, x, y):
        """Place the yellow sphere at an exact WORLD (x, y)."""
        self.data.qpos[self.qadr_sx] = float(x) - float(self.sphere_base_xy[0])
        self.data.qpos[self.qadr_sy] = float(y) - float(self.sphere_base_xy[1])
        self.data.qvel[self.dof_sx] = 0.0
        self.data.qvel[self.dof_sy] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _compute_rx_signal(self, currents):
        rx_center = self.data.xpos[self.rx_body_id].copy()
        ball_pos = self.data.xpos[self.sphere_body_id].copy()
        B_ball = compute_B_total(ball_pos, self.data, self.site_ids, self.coil_axes, currents)
        m = magnetic_moment_from_B(B_ball)
        B_rx = rx_sensitivity_B(ball_pos, rx_center, RX_AXIS)
        flux = float(np.dot(m, B_rx))
        t_now = float(self.data.time)
        dt_sig = t_now - self.prev_t
        u = 0.0
        if dt_sig > 1e-12:
            u = -(flux - self.prev_flux) / dt_sig
        self.prev_flux = flux
        self.prev_t = t_now
        self.u_rx = float(u)
        return float(flux), float(u)

    def _obs(self):
        ball_xy, ball_v = self._get_ball_state()
        rel = self._target_xy - ball_xy
        return np.array([
            ball_xy[0], ball_xy[1],
            ball_v[0], ball_v[1],
            self.ffp_vis[0], self.ffp_vis[1],
            rel[0], rel[1],
            self.u_rx,
            self.I_drive_x / self.drive_current_max,
            self.I_drive_y / self.drive_current_max,
        ], dtype=np.float32)

    # -- gym API -----------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        # FFP marker
        self.data.qpos[self.qadr_x] = 0.0
        self.data.qpos[self.qadr_y] = 0.0
        self.data.qpos[self.qadr_z] = float(Z_REF)

        self.data.qvel[:] = 0.0
        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.ffp_xy[:] = 0.0
        self.ffp_vis[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self._target_xy = self._get_target_xy()

        # --- FIXED START at world (0, 0), as requested ---
        self._set_ball_world_xy(START_XY_WORLD[0], START_XY_WORLD[1])

        self.prev_flux = 0.0
        self.prev_t = float(self.data.time)
        self.u_rx = 0.0
        self.steps = 0

        currents = self._currents_from_action(np.array([0.0, 0.0], dtype=np.float32))
        ffp_cmd, _ = ffp_from_currents_xy(self.data, self.site_ids, self.coil_axes, currents, z=Z_REF)
        self.ffp_xy = ffp_cmd.copy()
        self.ffp_vis = ffp_cmd.copy()
        self._compute_rx_signal(currents)

        ball_xy, _ = self._get_ball_state()
        self._prev_dist = float(np.linalg.norm(self._target_xy - ball_xy))
        self._prev_action[:] = 0.0

        return self._obs(), {}

    def step(self, action):
        self.steps += 1
        action = np.asarray(action, dtype=np.float32)
        currents = self._currents_from_action(action)

        ffp_cmd, B_ffp = ffp_from_currents_xy(self.data, self.site_ids, self.coil_axes, currents, z=Z_REF)
        self.ffp_xy = ffp_cmd.copy()
        self.ffp_vis = (1.0 - FFP_SMOOTH_ALPHA) * self.ffp_vis + FFP_SMOOTH_ALPHA * self.ffp_xy

        for _ in range(self.frame_skip):
            ball_pos_pre = self.data.xpos[self.sphere_body_id].copy()
            vx_pre = float(self.data.qvel[self.dof_sx])
            vy_pre = float(self.data.qvel[self.dof_sy])
            ball_vel_pre = np.array([vx_pre, vy_pre, 0.0], dtype=float)

            F, _ = compute_magnetic_force(
                ball_pos_pre, ball_vel_pre, self.sphere_mass,
                self.data, self.site_ids, self.coil_axes, currents
            )

            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_sx] = float(F[0])
            self.data.qfrc_applied[self.dof_sy] = float(F[1])

            mujoco.mj_step(self.model, self.data)

        self.data.qpos[self.qadr_x] = float(self.ffp_vis[0])
        self.data.qpos[self.qadr_y] = float(self.ffp_vis[1])
        self.data.qpos[self.qadr_z] = float(Z_REF)
        mujoco.mj_forward(self.model, self.data)

        self._compute_rx_signal(currents)

        ball_xy, ball_v = self._get_ball_state()
        dist = float(np.linalg.norm(self._target_xy - ball_xy))
        speed = float(np.linalg.norm(ball_v))

        out_of_bounds = (abs(ball_xy[0]) > MAZE_LIMIT) or (abs(ball_xy[1]) > MAZE_LIMIT)

        # --- EXACT-TARGET success: tight radius AND (almost) at rest ---
        success = (dist < self.target_thresh) and (speed < self.settle_vel)

        timeout = self.steps >= self.max_steps

        progress = float(self._prev_dist - dist)
        self._prev_dist = dist

        act_pen = float(action[0] * action[0] + action[1] * action[1])
        smooth_pen = float(np.sum((action.astype(float) - self._prev_action) ** 2))
        self._prev_action = action.astype(float).copy()

        vel_pen = float(ball_v[0] * ball_v[0] + ball_v[1] * ball_v[1])

        # --- reward tuning parametrised reward (sweep targets these 5 constants) ---
        reward = self.w_progress * progress
        reward -= self.w_act * act_pen
        reward -= self.w_smooth * smooth_pen
        reward -= self.w_vel * vel_pen
        reward -= self.time_penalty  # standing still (e.g. stuck on a wall) now costs

        if success:
            reward += self.terminal
        if out_of_bounds:
            reward -= self.terminal

        reward = reward / REWARD_SCALE  # critic fix from this meeting

        if success and SNAP_ON_SUCCESS:
            # Final frame: yellow EXACTLY on green (visual + logged position).
            self._set_ball_world_xy(self._target_xy[0], self._target_xy[1])
            ball_xy, ball_v = self._get_ball_state()
            dist = 0.0

        terminated = bool(success or out_of_bounds)
        truncated = bool((not terminated) and timeout)

        info = {
            "dist": dist,
            "progress": progress,
            "success": success,
            "out_of_bounds": out_of_bounds,
            "speed": speed,
            "I_drive_x": self.I_drive_x,
            "I_drive_y": self.I_drive_y,
            "ffp_xy": self.ffp_vis.copy(),
            "|B@FFP|": float(np.linalg.norm(B_ffp)),
            "u_rx": float(self.u_rx),
            "ball_xy_world": ball_xy.copy(),
            "target_xy_world": self._target_xy.copy(),
        }

        if self.render_mode == "human":
            self.render()

        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            try:
                self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_SITES] = 0
            except Exception:
                pass
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
        self.viewer = None


def make_env(render_mode, frameskip, maxsteps, drive_max, reward_params=None, env_kwargs=None):
    def _thunk():
        return MPIScannerEnvG2(render_mode=render_mode, frame_skip=frameskip,
                               max_steps=maxsteps, drive_current_max=drive_max,
                               reward_params=reward_params, **(env_kwargs or {}))
    return _thunk


# ---------------------------------------------------------------------------
# PPO training (critic-fix settings baked in)
# ---------------------------------------------------------------------------
def build_ppo(env, seed, log_dir=None):
    from stable_baselines3 import PPO
    return PPO(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed,
        n_steps=256,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.99,
        n_epochs=5,
        learning_rate=3e-4,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.7,          # reward tuning critic fix
        clip_range_vf=0.2,    # reward tuning critic fix
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        device="auto",
    )


class EpisodeStatsCallback:
    """Factory producing an SB3 callback that tracks success rate and
    mean final distance, optionally reporting to an Optuna trial."""

    def __new__(cls, print_every_steps=5000, trial=None, report_every=10000):
        from stable_baselines3.common.callbacks import BaseCallback

        class _CB(BaseCallback):
            def __init__(self):
                super().__init__()
                self.print_every_steps = int(print_every_steps)
                self.last_print = 0
                self.last_time = time.time()
                self.ep_success = []
                self.ep_dist_end = []
                self.trial = trial
                self.report_every = int(report_every)
                self.last_report = 0

            def _on_step(self) -> bool:
                infos = self.locals.get("infos", [])
                dones = self.locals.get("dones", None)

                if infos:
                    for info in infos:
                        if isinstance(info, dict) and "dist" in info:
                            self.logger.record("custom/dist", float(info["dist"]))

                if dones is not None and infos:
                    for d, info in zip(dones, infos):
                        if d and isinstance(info, dict):
                            self.ep_success.append(1.0 if info.get("success", False) else 0.0)
                            self.ep_dist_end.append(float(info.get("dist", np.nan)))

                if (self.num_timesteps - self.last_print) >= self.print_every_steps:
                    now = time.time()
                    dt = max(1e-9, now - self.last_time)
                    sps = float(self.print_every_steps) / dt
                    self.last_time = now
                    self.last_print = self.num_timesteps
                    sr = float(np.mean(self.ep_success[-50:])) if self.ep_success else 0.0
                    dm = float(np.nanmean(self.ep_dist_end[-50:])) if self.ep_dist_end else float("nan")
                    print(f"steps={self.num_timesteps} sps={sps:.1f} "
                          f"success_rate(50)={sr:.2f} mean_final_dist(50)={dm:.3f}", flush=True)

                # Optuna pruning hook
                if self.trial is not None and (self.num_timesteps - self.last_report) >= self.report_every:
                    self.last_report = self.num_timesteps
                    score = self._score()
                    self.trial.report(score, step=self.num_timesteps)
                    import optuna
                    if self.trial.should_prune():
                        raise optuna.TrialPruned()
                return True

            def _score(self):
                sr = float(np.mean(self.ep_success[-50:])) if self.ep_success else 0.0
                dm = float(np.nanmean(self.ep_dist_end[-50:])) if self.ep_dist_end else 0.2
                if np.isnan(dm):
                    dm = 0.2
                # Higher is better: success rate dominant, distance tiebreaker.
                return sr - dm

        return _CB()


def run_training(reward_params, total_timesteps, frameskip, maxsteps, drive_max,
                 seed, log_dir=None, save_path=None, trial=None,
                 env_kwargs=None, resume_from=None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    from stable_baselines3.common.logger import configure

    env = DummyVecEnv([make_env("none", frameskip, maxsteps, drive_max, reward_params, env_kwargs)])
    env = VecMonitor(env)

    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from {resume_from}", flush=True)
        model = PPO.load(resume_from, env=env, device="auto")
    else:
        model = build_ppo(env, seed, log_dir)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    cb = EpisodeStatsCallback(print_every_steps=5000, trial=trial)
    try:
        model.learn(total_timesteps=int(total_timesteps), callback=cb,
                    progress_bar=True, reset_num_timesteps=(resume_from is None))
        if save_path:
            model.save(save_path)
            print(f"saved_model={save_path}", flush=True)
    except KeyboardInterrupt:
        if save_path:
            model.save(save_path)
            print(f"interrupted -> saved_model={save_path}", flush=True)
    finally:
        env.close()

    sr = float(np.mean(cb.ep_success[-50:])) if cb.ep_success else 0.0
    dm = float(np.nanmean(cb.ep_dist_end[-50:])) if cb.ep_dist_end else float("nan")
    return sr, dm, cb._score()


# ---------------------------------------------------------------------------
# reward tuning: the sweep itself
# ---------------------------------------------------------------------------
def tune_optuna(n_trials, trial_timesteps, frameskip, maxsteps, drive_max, seed,
                study_name="reward_tuning_constants", out_json="reward_tuning_best_params.json"):
    import optuna

    def objective(trial):
        reward_params = dict(
            w_progress=trial.suggest_float("w_progress", 2.0, 30.0, log=True),
            w_act=trial.suggest_float("w_act", 0.001, 0.2, log=True),
            w_smooth=trial.suggest_float("w_smooth", 0.001, 0.1, log=True),
            w_vel=trial.suggest_float("w_vel", 0.0002, 0.02, log=True),
            terminal=trial.suggest_float("terminal", 10.0, 100.0),
        )
        print(f"\n=== Trial {trial.number}: {reward_params} ===", flush=True)
        sr, dm, score = run_training(
            reward_params, trial_timesteps, frameskip, maxsteps, drive_max,
            seed=seed + trial.number, trial=trial,
        )
        print(f"Trial {trial.number}: success={sr:.2f} mean_dist={dm:.3f} score={score:.3f}", flush=True)
        return score

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=int(trial_timesteps * 0.4)),
    )
    study.optimize(objective, n_trials=int(n_trials))

    print("\n===== reward tuning sweep finished =====")
    print("Best score:", study.best_value)
    print("Best reward constants:", study.best_params)
    with open(out_json, "w") as f:
        json.dump({"best_score": study.best_value, "best_params": study.best_params}, f, indent=2)
    print(f"Saved -> {out_json}")
    return study.best_params


def tune_grid(trial_timesteps, frameskip, maxsteps, drive_max, seed,
              out_json="reward_tuning_grid_results.json"):
    """Coarse grid around the manual values — no extra dependencies."""
    grid = {
        "w_progress": [5.0, 10.0, 20.0],
        "w_act": [0.01, 0.02, 0.05],
        "w_smooth": [0.005, 0.01],
        "w_vel": [0.001, 0.002],
        "terminal": [25.0, 50.0],
    }
    # Vary one axis at a time around the manual baseline (full grid = 72 runs,
    # too expensive; one-at-a-time = 12 runs and still tells you sensitivity).
    results = []
    baseline = dict(DEFAULT_REWARD)
    tried = set()
    for key, values in grid.items():
        for v in values:
            params = dict(baseline)
            params[key] = v
            sig = tuple(sorted(params.items()))
            if sig in tried:
                continue
            tried.add(sig)
            print(f"\n=== Grid run: {params} ===", flush=True)
            sr, dm, score = run_training(
                params, trial_timesteps, frameskip, maxsteps, drive_max, seed=seed,
            )
            results.append({"params": params, "success_rate": sr, "mean_final_dist": dm, "score": score})
            print(f"-> success={sr:.2f} mean_dist={dm:.3f} score={score:.3f}", flush=True)

    results.sort(key=lambda r: r["score"], reverse=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print("\n===== Grid finished; top 3 =====")
    for r in results[:3]:
        print(r)
    print(f"Saved -> {out_json}")
    return results[0]["params"] if results else baseline


# ---------------------------------------------------------------------------
# Play: watch yellow start at (0,0) and end EXACTLY on green
# ---------------------------------------------------------------------------
def demo_sim(frameskip, maxsteps, drive_max, env_kwargs=None, episodes=3):
    """Scripted physics demo — NO trained model needed.

    Each step we evaluate 8 candidate drive-coil actions, compute the actual
    magnetic force they would produce at the ball's position, and pick the
    one best aligned with where we want to go (with velocity damping so the
    ball brakes and settles instead of overshooting). This is robust to the
    sign convention of the FFP/gradient force.
    """
    env = MPIScannerEnvG2(render_mode="human", frame_skip=frameskip,
                          max_steps=maxsteps, drive_current_max=drive_max,
                          **(env_kwargs or {}))

    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    candidates = [np.array([np.cos(a), np.sin(a)], dtype=np.float32) for a in angles]
    candidates.append(np.zeros(2, dtype=np.float32))  # "coast" option

    for ep in range(episodes):
        obs, _ = env.reset()
        while True:
            ball_xy, ball_v = env._get_ball_state()
            to_target = env._target_xy - ball_xy
            dist = float(np.linalg.norm(to_target))

            # Desired push: toward target, minus damping so we can stop on it.
            desired = to_target - 0.8 * ball_v
            dn = float(np.linalg.norm(desired))
            if dn > 1e-9:
                desired = desired / dn

            # Scale action magnitude down near the target (gentle final approach)
            mag = float(np.clip(dist / 0.05, 0.15, 1.0))

            ball_pos3 = np.array([ball_xy[0], ball_xy[1], Z_REF], dtype=float)
            ball_vel3 = np.array([ball_v[0], ball_v[1], 0.0], dtype=float)

            best_a, best_score = np.zeros(2, dtype=np.float32), -np.inf
            for c in candidates:
                a = (c * mag).astype(np.float32)
                currents = env._currents_from_action(a)
                F, _ = compute_magnetic_force(ball_pos3, ball_vel3, env.sphere_mass,
                                              env.data, env.site_ids, env.coil_axes, currents)
                score = float(F[0] * desired[0] + F[1] * desired[1])
                if score > best_score:
                    best_score, best_a = score, a

            obs, reward, terminated, truncated, info = env.step(best_a)
            env.render()
            if terminated or truncated:
                print(f"[demo ep {ep+1}] success={info['success']} dist={info['dist']:.4f} "
                      f"ball={info['ball_xy_world']} target={info['target_xy_world']}", flush=True)
                if info["success"]:
                    time.sleep(2.0)  # hold: yellow exactly on green
                break
    env.close()


def play_ppo(model_path, frameskip, maxsteps, drive_max, reward_params=None,
             env_kwargs=None, episodes=0, deterministic=True):
    """Live viewer playback. episodes=0 -> loop forever.
    deterministic=False -> sample actions like during training, so each
    episode differs even with the fixed (0,0) start."""
    from stable_baselines3 import PPO

    env = MPIScannerEnvG2(render_mode="human", frame_skip=frameskip, max_steps=maxsteps,
                          drive_current_max=drive_max, reward_params=reward_params,
                          **(env_kwargs or {}))
    model = PPO.load(model_path)

    done_eps, n_success, final_dists = 0, 0, []
    obs, _ = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        if terminated or truncated:
            done_eps += 1
            ok = bool(info.get("success", False))
            n_success += int(ok)
            final_dists.append(float(info.get("dist", np.nan)))
            print(
                f"[episode {done_eps}{'/' + str(episodes) if episodes else ''}] success={ok} "
                f"out_of_bounds={info.get('out_of_bounds', False)} dist={info.get('dist', None)} "
                f"ball_xy_world={info.get('ball_xy_world', None)} target={info.get('target_xy_world', None)}",
                flush=True
            )
            if ok:
                time.sleep(1.5)  # hold the final frame: yellow exactly on green
            if episodes and done_eps >= episodes:
                print(f"\n===== play summary: {n_success}/{done_eps} success, "
                      f"mean_final_dist={np.nanmean(final_dists):.4f} m =====", flush=True)
                break
            obs, _ = env.reset()
    env.close()


def record_ppo(model_path, frameskip, maxsteps, drive_max, reward_params=None,
               env_kwargs=None, episodes=1, out_path="reward_tuning_episode.mp4",
               width=800, height=600, video_fps=30):
    """Run the trained model through WHOLE episodes offscreen and save an MP4.

    Requires:  pip install imageio imageio-ffmpeg
    Top-down camera over the arena; one frame per env step; on success the
    final frame (yellow exactly on green) is held for ~1.5 s.
    """
    import imageio
    from stable_baselines3 import PPO

    env = MPIScannerEnvG2(render_mode="none", frame_skip=frameskip, max_steps=maxsteps,
                          drive_current_max=drive_max, reward_params=reward_params,
                          **(env_kwargs or {}))
    model = PPO.load(model_path)

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.03]
    cam.distance = 0.75
    cam.elevation = -90.0   # top-down view of the arena
    cam.azimuth = 90.0

    frames = []
    for ep in range(episodes):
        obs, _ = env.reset()
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render().copy())
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
            if terminated or truncated:
                print(f"[record ep {ep+1}] steps={env.steps} success={info['success']} "
                      f"dist={info['dist']:.4f} ball={info['ball_xy_world']} "
                      f"target={info['target_xy_world']}", flush=True)
                hold = int(video_fps * 1.5) if info["success"] else int(video_fps * 0.5)
                frames.extend([frames[-1]] * hold)
                break

    imageio.mimsave(out_path, frames, fps=video_fps)
    print(f"saved_video={out_path}  ({len(frames)} frames, {len(frames)/video_fps:.1f} s)", flush=True)
    env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true", help="single training run")
    p.add_argument("--tune", action="store_true", help="Optuna sweep over the 5 reward constants (reward tuning)")
    p.add_argument("--grid", action="store_true", help="one-at-a-time grid sweep (no optuna needed)")
    p.add_argument("--play", action="store_true")
    p.add_argument("--demo", action="store_true",
                   help="scripted simulation demo (no trained model): (0,0) -> green target")
    p.add_argument("--record", action="store_true",
                   help="run trained model through whole episodes and save an MP4")
    p.add_argument("--video", type=str, default="reward_tuning_episode.mp4", help="output for --record")
    p.add_argument("--episodes", type=int, default=3, help="episodes for --demo/--play/--record")
    p.add_argument("--stochastic", action="store_true",
                   help="--play samples actions (like training) so each episode differs")
    p.add_argument("--timesteps", type=int, default=100000)
    p.add_argument("--trial_timesteps", type=int, default=40000, help="steps per sweep trial")
    p.add_argument("--n_trials", type=int, default=30)
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--maxsteps", type=int, default=500)
    p.add_argument("--drive_max", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", type=str, default="ppo_reward_tuning_logs")
    p.add_argument("--save", type=str, default="ppo_reward_tuning.zip")
    p.add_argument("--load", type=str, default="ppo_reward_tuning.zip")
    p.add_argument("--best_json", type=str, default="reward_tuning_best_params.json",
                   help="if this file exists, --train/--play use its constants")
    # manual overrides of the 5 constants
    p.add_argument("--w_progress", type=float, default=None)
    p.add_argument("--w_act", type=float, default=None)
    p.add_argument("--w_smooth", type=float, default=None)
    p.add_argument("--w_vel", type=float, default=None)
    p.add_argument("--terminal", type=float, default=None)
    # NEW: success-condition and stall-fix knobs
    p.add_argument("--thresh", type=float, default=TARGET_THRESH,
                   help="success radius in meters (curriculum: 0.02 -> 0.01 -> 0.005)")
    p.add_argument("--settle_vel", type=float, default=SETTLE_VEL,
                   help="max speed at success; set 999 to disable the stop condition")
    p.add_argument("--time_penalty", type=float, default=0.0,
                   help="per-step cost (pre /50); e.g. 0.02 discourages stalling at walls")
    p.add_argument("--resume", type=str, default=None,
                   help="path to a saved .zip to continue training from")
    p.add_argument("--curriculum", action="store_true",
                   help="staged training: 2cm -> 1cm -> 5mm, same model carried through")
    p.add_argument("--stage_timesteps", type=int, default=80000,
                   help="timesteps per curriculum stage")
    args = p.parse_args()

    # assemble reward params: defaults <- best_json <- CLI overrides
    reward_params = dict(DEFAULT_REWARD)
    if os.path.exists(args.best_json):
        with open(args.best_json) as f:
            data = json.load(f)
        reward_params.update(data.get("best_params", {}))
        print(f"Loaded tuned constants from {args.best_json}: {reward_params}")
    for k in ("w_progress", "w_act", "w_smooth", "w_vel", "terminal"):
        v = getattr(args, k)
        if v is not None:
            reward_params[k] = float(v)

    env_kwargs = dict(target_thresh=args.thresh, settle_vel=args.settle_vel,
                      time_penalty=args.time_penalty)

    if args.curriculum:
        # Stage 1: easy success radius, no stop condition, anti-stall penalty.
        # Stages 2-3: tighten radius, then require a genuine stop on the target.
        stages = [
            dict(target_thresh=0.020, settle_vel=999.0, time_penalty=args.time_penalty or 0.02),
            dict(target_thresh=0.010, settle_vel=0.05,  time_penalty=args.time_penalty or 0.02),
            dict(target_thresh=0.005, settle_vel=args.settle_vel, time_penalty=args.time_penalty or 0.02),
        ]
        resume = None
        for i, ek in enumerate(stages, 1):
            print(f"\n===== Curriculum stage {i}/3: {ek} =====", flush=True)
            sr, dm, _ = run_training(reward_params, args.stage_timesteps, args.frameskip,
                                     args.maxsteps, args.drive_max, args.seed,
                                     log_dir=os.path.join(args.logdir, f"stage{i}"),
                                     save_path=args.save, env_kwargs=ek, resume_from=resume)
            print(f"stage {i} done: success_rate(50)={sr:.2f} mean_final_dist(50)={dm:.3f}")
            resume = args.save  # carry the same model into the next stage
    elif args.tune:
        best = tune_optuna(args.n_trials, args.trial_timesteps, args.frameskip,
                           args.maxsteps, args.drive_max, args.seed)
        print("\nNow run the final training with:")
        print(f"  python {os.path.basename(__file__)} --curriculum")
    elif args.grid:
        tune_grid(args.trial_timesteps, args.frameskip, args.maxsteps, args.drive_max, args.seed)
    elif args.train:
        print(f"Training with reward constants: {reward_params} env={env_kwargs}")
        sr, dm, _ = run_training(reward_params, args.timesteps, args.frameskip,
                                 args.maxsteps, args.drive_max, args.seed,
                                 log_dir=args.logdir, save_path=args.save,
                                 env_kwargs=env_kwargs, resume_from=args.resume)
        print(f"final: success_rate(50)={sr:.2f} mean_final_dist(50)={dm:.3f}")
    elif args.play:
        play_ppo(args.load, args.frameskip, args.maxsteps, args.drive_max,
                 reward_params, env_kwargs, episodes=args.episodes,
                 deterministic=not args.stochastic)
    elif args.record:
        record_ppo(args.load, args.frameskip, args.maxsteps, args.drive_max,
                   reward_params, env_kwargs, episodes=args.episodes, out_path=args.video)
    elif args.demo:
        demo_sim(args.frameskip, args.maxsteps, args.drive_max,
                 env_kwargs=env_kwargs, episodes=args.episodes)
    else:
        print("Run with --curriculum, --tune, --grid, --train, --play, --record or --demo", flush=True)


if __name__ == "__main__":
    main()