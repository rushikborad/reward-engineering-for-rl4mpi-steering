
import argparse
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

# reaching task settings
TARGET_THRESH = 0.02        # baseline 2 cm success radius (same as slide results)
SPAWN_LIMIT = 0.13          # random spawn range: uniform in [-0.13, 0.13]^2
MIN_SPAWN_DIST = 0.05       # spawn at least this far from the target


# ---------------------------------------------------------------------------
# Physics helpers (identical to the baseline)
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
    F_mag[2] = 0.0   # sphere motion stays constrained to the XY plane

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
# Environment (reaching task)
# ---------------------------------------------------------------------------
class MPIScannerEnvG1(gym.Env):
    """MPI steering with random spawn and selectable action dimensionality.

    mode="xyz": actions (ax, ay, az) -> X, Y, Z drive-coil currents.
    mode="xy" : actions (ax, ay); Z drive fixed to 0 (baseline for comparison).
    Observation layout is IDENTICAL in both modes (Iz slot = 0 in xy mode).
    """

    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    def __init__(self, render_mode="none", frame_skip=2, max_steps=500,
                 drive_current_max=240.0, mode="xyz", target_thresh=TARGET_THRESH):
        super().__init__()
        assert mode in ("xy", "xyz")
        self.mode = mode
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.drive_current_max = float(drive_current_max)
        self.target_thresh = float(target_thresh)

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

        act_dim = 3 if self.mode == "xyz" else 2
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(act_dim,), dtype=np.float32)
        # ball(2) + vel(2) + ffp(2) + rel(2) + u_rx(1) + currents(3)  -> 12 in BOTH modes
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)

        self.viewer = None

        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.I_drive_z = 0.0
        self.ffp_xy = np.zeros(2, dtype=float)
        self.ffp_vis = np.zeros(2, dtype=float)

        self.prev_flux = 0.0
        self.prev_t = 0.0
        self.u_rx = 0.0

        self.steps = 0
        self._target_xy = np.zeros(2, dtype=float)
        self._prev_dist = None
        self._prev_action = np.zeros(3, dtype=float)

        mujoco.mj_forward(self.model, self.data)

    # -- helpers -----------------------------------------------------------
    def _action3(self, action):
        """Pad xy actions with az=0 so downstream code is mode-agnostic."""
        a = np.zeros(3, dtype=float)
        a[:len(action)] = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.mode == "xy":
            a[2] = 0.0
        return a

    def _currents_from_action(self, action):
        a = self._action3(action)
        self.I_drive_x = a[0] * self.drive_current_max
        self.I_drive_y = a[1] * self.drive_current_max
        self.I_drive_z = a[2] * self.drive_current_max   # NEW: Z drive pair

        return {
            "sel_x_neg": +I_SEL_X, "sel_x_pos": -I_SEL_X,
            "sel_y_neg": +I_SEL_Y, "sel_y_pos": -I_SEL_Y,
            "sel_z_neg": +I_SEL_Z, "sel_z_pos": -I_SEL_Z,
            "drv_x_neg": self.I_drive_x, "drv_x_pos": self.I_drive_x,
            "drv_y_neg": self.I_drive_y, "drv_y_pos": self.I_drive_y,
            "drv_z_neg": self.I_drive_z, "drv_z_pos": self.I_drive_z,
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
        self.data.qpos[self.qadr_sx] = float(x) - float(self.sphere_base_xy[0])
        self.data.qpos[self.qadr_sy] = float(y) - float(self.sphere_base_xy[1])
        self.data.qvel[self.dof_sx] = 0.0
        self.data.qvel[self.dof_sy] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _sample_random_spawn(self, target_xy):
        """Uniform random spawn anywhere in the maze, away from target/walls."""
        for _ in range(200):
            x = float(self.np_random.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
            y = float(self.np_random.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
            if np.hypot(x - target_xy[0], y - target_xy[1]) >= MIN_SPAWN_DIST:
                return x, y
        return -target_xy[0], -target_xy[1]  # fallback: opposite side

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
            self.I_drive_z / self.drive_current_max,
        ], dtype=np.float32)

    # -- gym API -----------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        self.data.qpos[self.qadr_x] = 0.0
        self.data.qpos[self.qadr_y] = 0.0
        self.data.qpos[self.qadr_z] = float(Z_REF)

        self.data.qvel[:] = 0.0
        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.I_drive_z = 0.0
        self.ffp_xy[:] = 0.0
        self.ffp_vis[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self._target_xy = self._get_target_xy()

        # --- RANDOM SPAWN anywhere in the maze (reaching task) ---
        sx, sy = self._sample_random_spawn(self._target_xy)
        self._set_ball_world_xy(sx, sy)

        self.prev_flux = 0.0
        self.prev_t = float(self.data.time)
        self.u_rx = 0.0
        self.steps = 0

        currents = self._currents_from_action(np.zeros(self.action_space.shape, dtype=np.float32))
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
        a3 = self._action3(action)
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

        out_of_bounds = (abs(ball_xy[0]) > MAZE_LIMIT) or (abs(ball_xy[1]) > MAZE_LIMIT)
        success = dist < self.target_thresh
        timeout = self.steps >= self.max_steps

        # --- Baseline reward formula (slide), extended naturally to az ---
        progress = float(self._prev_dist - dist)
        self._prev_dist = dist

        act_pen = float(np.sum(a3 * a3))                       # ax^2+ay^2(+az^2)
        smooth_pen = float(np.sum((a3 - self._prev_action) ** 2))
        self._prev_action = a3.copy()
        vel_pen = float(ball_v[0] * ball_v[0] + ball_v[1] * ball_v[1])

        reward = 10.0 * progress
        reward -= 0.02 * act_pen
        reward -= 0.01 * smooth_pen
        reward -= 0.002 * vel_pen
        if success:
            reward += 50.0
        if out_of_bounds:
            reward -= 50.0
        reward = reward / 50.0

        terminated = bool(success or out_of_bounds)
        truncated = bool((not terminated) and timeout)

        info = {
            "dist": dist,
            "progress": progress,
            "success": success,
            "out_of_bounds": out_of_bounds,
            "steps": self.steps,
            "I_drive_x": self.I_drive_x,
            "I_drive_y": self.I_drive_y,
            "I_drive_z": self.I_drive_z,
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


def make_env(render_mode, frameskip, maxsteps, drive_max, mode, thresh):
    def _thunk():
        return MPIScannerEnvG1(render_mode=render_mode, frame_skip=frameskip,
                               max_steps=maxsteps, drive_current_max=drive_max,
                               mode=mode, target_thresh=thresh)
    return _thunk


class EpisodeRecorder(gym.Wrapper):
    """Records EVERY episode during training as its own MP4.

    Files: <out_dir>/ep_00001_success.mp4 / ep_00002_timeout.mp4 / ...
    every=1 records all episodes; every=5 records every 5th, etc.
    WARNING: rendering each step roughly halves training speed and a full
    100K run produces ~200 videos (a few GB). Use every>1 if that's too much.
    """

    def __init__(self, env, out_dir="train_videos", every=1,
                 width=640, height=480, video_fps=30):
        super().__init__(env)
        import imageio  # fail early if missing
        self._imageio = imageio
        self.out_dir = out_dir
        self.every = max(1, int(every))
        self.video_fps = int(video_fps)
        os.makedirs(out_dir, exist_ok=True)
        env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
        env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
        self.renderer = mujoco.Renderer(env.model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.0, 0.0, 0.03]
        self.cam.distance = 0.75
        self.cam.elevation = -90.0
        self.cam.azimuth = 90.0
        self.ep_idx = 0
        self.frames = []
        self.recording = False

    def _snap(self):
        if self.recording:
            self.renderer.update_scene(self.env.data, camera=self.cam)
            self.frames.append(self.renderer.render().copy())

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ep_idx += 1
        self.recording = (self.ep_idx % self.every == 0)
        self.frames = []
        self._snap()
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self._snap()
        if (term or trunc) and self.recording and self.frames:
            tag = "success" if info.get("success") else ("oob" if info.get("out_of_bounds") else "timeout")
            path = os.path.join(self.out_dir, f"ep_{self.ep_idx:05d}_{tag}.mp4")
            self._imageio.mimsave(path, self.frames, fps=self.video_fps)
            self.frames = []
        return obs, r, term, trunc, info


def make_recorded_env(frameskip, maxsteps, drive_max, mode, thresh, out_dir, every):
    def _thunk():
        base = MPIScannerEnvG1(render_mode="none", frame_skip=frameskip,
                               max_steps=maxsteps, drive_current_max=drive_max,
                               mode=mode, target_thresh=thresh)
        return EpisodeRecorder(base, out_dir=out_dir, every=every)
    return _thunk


# ---------------------------------------------------------------------------
# Training (baseline PPO settings with the critic fixes)
# ---------------------------------------------------------------------------
def train(mode, total_timesteps, frameskip, maxsteps, drive_max, seed,
          log_dir, save_path, thresh, record_dir=None, record_every=1):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.callbacks import BaseCallback

    if record_dir:
        print(f"Recording EVERY {record_every} episode(s) to {record_dir}/ "
              f"(expect slower training and ~GBs of video)", flush=True)
        env = DummyVecEnv([make_recorded_env(frameskip, maxsteps, drive_max,
                                             mode, thresh, record_dir, record_every)])
    else:
        env = DummyVecEnv([make_env("none", frameskip, maxsteps, drive_max, mode, thresh)])
    env = VecMonitor(env)

    model = PPO(
        "MlpPolicy", env, verbose=0, seed=seed,
        n_steps=256, batch_size=256, gae_lambda=0.95, gamma=0.99,
        n_epochs=5, learning_rate=3e-4, clip_range=0.2, ent_coef=0.0,
        vf_coef=0.7, clip_range_vf=0.2,      # critic fixes (reward tuning, kept)
        max_grad_norm=0.5, tensorboard_log=log_dir, device="auto",
    )
    os.makedirs(log_dir, exist_ok=True)
    model.set_logger(configure(log_dir, ["stdout", "csv", "tensorboard"]))

    class Stats(BaseCallback):
        def __init__(self):
            super().__init__()
            self.succ, self.dists, self.lens = [], [], []
            self.last_print, self.last_time = 0, time.time()

        def _on_step(self):
            infos = self.locals.get("infos", [])
            dones = self.locals.get("dones", None)
            for info in infos:
                if isinstance(info, dict) and "dist" in info:
                    self.logger.record("custom/dist", float(info["dist"]))
            if dones is not None:
                for d, info in zip(dones, infos):
                    if d and isinstance(info, dict):
                        self.succ.append(1.0 if info.get("success") else 0.0)
                        self.dists.append(float(info.get("dist", np.nan)))
                        self.lens.append(int(info.get("steps", 0)))
            if (self.num_timesteps - self.last_print) >= 5000:
                now = time.time()
                sps = 5000.0 / max(1e-9, now - self.last_time)
                self.last_time, self.last_print = now, self.num_timesteps
                sr = float(np.mean(self.succ[-50:])) if self.succ else 0.0
                dm = float(np.nanmean(self.dists[-50:])) if self.dists else float("nan")
                lm = float(np.mean(self.lens[-50:])) if self.lens else 0.0
                print(f"[{mode}] steps={self.num_timesteps} sps={sps:.1f} "
                      f"success_rate(50)={sr:.2f} mean_final_dist(50)={dm:.3f} "
                      f"mean_ep_len(50)={lm:.0f}", flush=True)
            return True

    cb = Stats()
    try:
        model.learn(total_timesteps=int(total_timesteps), callback=cb, progress_bar=True)
        model.save(save_path)
        print(f"saved_model={save_path}", flush=True)
    except KeyboardInterrupt:
        model.save(save_path)
        print(f"interrupted -> saved_model={save_path}", flush=True)
    finally:
        env.close()

    sr = float(np.mean(cb.succ[-50:])) if cb.succ else 0.0
    dm = float(np.nanmean(cb.dists[-50:])) if cb.dists else float("nan")
    print(f"[{mode}] final: success_rate(50)={sr:.2f} mean_final_dist(50)={dm:.3f}")


# ---------------------------------------------------------------------------
# Evaluation: head-to-head xy vs xyz on the SAME random spawn sequence
# ---------------------------------------------------------------------------
def evaluate(episodes, frameskip, maxsteps, drive_max, thresh,
             xy_model="ppo_g1_xy.zip", xyz_model="ppo_g1_xyz.zip", seed=123):
    from stable_baselines3 import PPO

    results = {}
    for mode, path in (("xy", xy_model), ("xyz", xyz_model)):
        if not os.path.exists(path):
            print(f"[{mode}] model not found: {path} — skipping")
            continue
        env = MPIScannerEnvG1(render_mode="none", frame_skip=frameskip,
                              max_steps=maxsteps, drive_current_max=drive_max,
                              mode=mode, target_thresh=thresh)
        model = PPO.load(path)
        succ, dists, lens = [], [], []
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)   # same spawn sequence per mode
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                if term or trunc:
                    succ.append(1.0 if info["success"] else 0.0)
                    dists.append(info["dist"])
                    lens.append(info["steps"])
                    break
        env.close()
        results[mode] = dict(
            success_rate=float(np.mean(succ)),
            mean_final_dist=float(np.mean(dists)),
            mean_ep_len=float(np.mean(lens)),
            mean_ep_len_success=float(np.mean([l for l, s in zip(lens, succ) if s > 0.5]) if any(succ) else float("nan")),
        )
        print(f"[{mode}] {episodes} eps: success={results[mode]['success_rate']:.2%} "
              f"final_dist={results[mode]['mean_final_dist']:.3f} m "
              f"ep_len={results[mode]['mean_ep_len']:.0f} "
              f"ep_len(success only)={results[mode]['mean_ep_len_success']:.0f}", flush=True)

    if "xy" in results and "xyz" in results:
        print("\n===== reaching task comparison (same spawn sequence) =====")
        print(f"{'metric':28s} {'XY baseline':>14s} {'XYZ control':>14s}")
        for k in ("success_rate", "mean_final_dist", "mean_ep_len", "mean_ep_len_success"):
            print(f"{k:28s} {results['xy'][k]:>14.3f} {results['xyz'][k]:>14.3f}")


# ---------------------------------------------------------------------------
# Play / record
# ---------------------------------------------------------------------------
def play(model_path, mode, frameskip, maxsteps, drive_max, thresh, episodes, deterministic):
    from stable_baselines3 import PPO
    env = MPIScannerEnvG1(render_mode="human", frame_skip=frameskip, max_steps=maxsteps,
                          drive_current_max=drive_max, mode=mode, target_thresh=thresh)
    model = PPO.load(model_path)
    n_succ, dists = 0, []
    for ep in range(episodes):
        obs, _ = env.reset()
        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(action)
            env.render()
            if term or trunc:
                n_succ += int(info["success"])
                dists.append(info["dist"])
                print(f"[episode {ep+1}/{episodes}] success={info['success']} dist={info['dist']:.4f} "
                      f"spawn->target Iz_used={abs(info['I_drive_z'])>1e-6}", flush=True)
                if info["success"]:
                    time.sleep(1.0)
                break
    print(f"\n===== play summary: {n_succ}/{episodes} success, mean_final_dist={np.mean(dists):.4f} m =====")
    env.close()


def record(model_path, mode, frameskip, maxsteps, drive_max, thresh, episodes,
           out_path, deterministic, width=800, height=600, video_fps=30):
    import imageio
    from stable_baselines3 import PPO

    env = MPIScannerEnvG1(render_mode="none", frame_skip=frameskip, max_steps=maxsteps,
                          drive_current_max=drive_max, mode=mode, target_thresh=thresh)
    model = PPO.load(model_path)

    # Ensure the offscreen framebuffer is large enough (avoids the
    # "Image width > framebuffer width" error without editing the XML).
    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)

    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.03]
    cam.distance = 0.75
    cam.elevation = -90.0
    cam.azimuth = 90.0

    root, ext = os.path.splitext(out_path)
    ext = ext or ".mp4"
    for ep in range(episodes):
        frames = []
        obs, _ = env.reset()
        renderer.update_scene(env.data, camera=cam)
        frames.append(renderer.render().copy())
        while True:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(action)
            renderer.update_scene(env.data, camera=cam)
            frames.append(renderer.render().copy())
            if term or trunc:
                hold = int(video_fps * 1.5) if info["success"] else int(video_fps * 0.5)
                frames.extend([frames[-1]] * hold)
                print(f"[record ep {ep+1}/{episodes}] success={info['success']} dist={info['dist']:.4f}", flush=True)
                break
        ep_path = f"{root}_ep{ep+1:03d}{ext}"
        imageio.mimsave(ep_path, frames, fps=video_fps)
        print(f"saved_video={ep_path}", flush=True)
    env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--play", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--evaluate", action="store_true",
                   help="head-to-head xy vs xyz on identical random spawns")
    p.add_argument("--mode", type=str, default="xyz", choices=["xy", "xyz"],
                   help="xyz = 3D drive control (reaching task); xy = 2D baseline")
    p.add_argument("--timesteps", type=int, default=100000)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--maxsteps", type=int, default=500)
    p.add_argument("--drive_max", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thresh", type=float, default=TARGET_THRESH)
    p.add_argument("--logdir", type=str, default=None)
    p.add_argument("--save", type=str, default=None)
    p.add_argument("--load", type=str, default=None)
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--xy_model", type=str, default="ppo_g1_xy.zip")
    p.add_argument("--xyz_model", type=str, default="ppo_g1_xyz.zip")
    p.add_argument("--record_train", action="store_true",
                   help="save EVERY training episode as its own MP4 (slower!)")
    p.add_argument("--record_dir", type=str, default=None,
                   help="folder for training videos (default train_videos_<mode>)")
    p.add_argument("--record_every", type=int, default=1,
                   help="1 = all episodes; 5 = every 5th episode, etc.")
    args = p.parse_args()

    save = args.save or f"ppo_g1_{args.mode}.zip"
    load = args.load or f"ppo_g1_{args.mode}.zip"
    logdir = args.logdir or f"ppo_g1_{args.mode}_logs"
    video = args.video or f"g1_{args.mode}.mp4"

    if args.train:
        print(f"reaching task training: mode={args.mode} (action dim = {3 if args.mode=='xyz' else 2}), "
              f"random spawn, thresh={args.thresh}")
        rec_dir = (args.record_dir or f"train_videos_{args.mode}") if args.record_train else None
        train(args.mode, args.timesteps, args.frameskip, args.maxsteps,
              args.drive_max, args.seed, logdir, save, args.thresh,
              record_dir=rec_dir, record_every=args.record_every)
    elif args.evaluate:
        evaluate(args.episodes, args.frameskip, args.maxsteps, args.drive_max,
                 args.thresh, xy_model=args.xy_model, xyz_model=args.xyz_model)
    elif args.play:
        play(load, args.mode, args.frameskip, args.maxsteps, args.drive_max,
             args.thresh, args.episodes, deterministic=not args.stochastic)
    elif args.record:
        record(load, args.mode, args.frameskip, args.maxsteps, args.drive_max,
               args.thresh, args.episodes, video, deterministic=not args.stochastic)
    else:
        print("Run with --train, --evaluate, --play or --record")


if __name__ == "__main__":
    main()