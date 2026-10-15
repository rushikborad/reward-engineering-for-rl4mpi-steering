import argparse
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import gymnasium as gym
from gymnasium import spaces

MU0 = 4e-7 * np.pi
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environment/easy_3d_origin.xml")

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
ETA = 0.05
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
SPHERE_R = 0.006
TARGET_R = 0.004
TARGET_THRESH = SPHERE_R + TARGET_R

SPAWN_MIN_DIST = 0.070
SPAWN_FAR_MAX  = 0.140
SPAWN_MIN_START = 0.020
SPAWN_MIN_CURR_FRAC = 0.70
SPAWN_MAX_DIST = 0.085
SPAWN_MARGIN = 0.02

USE_FFP_START = False
FIXED_START_XY = (-0.020, -0.020)

RANDOM_START = True
START_RADIUS_MIN = 0.010
START_RADIUS_MAX = 0.100
WORKSPACE_CENTER_Z = 0.00

CURRICULUM = True
CURR_RADIUS_START = 0.010
CURR_THRESH_START = 0.035
CURR_PROMOTE_AT   = 0.35
CURR_RADIUS_STEP  = 0.004
CURR_THRESH_STEP  = 0.005
CURR_MIN_EPISODES = 25
START_MIN_DIST_TO_TARGET = 0.012
START_Z_MIN = -0.130
START_Z_MAX =  0.130

TARGET_XY = (-0.05, -0.05)
TARGET_Z  = -0.05

WAYPOINT_SPACING = 0.020
MAX_WAYPOINTS = 20
WAYPOINT_THRESH = 0.02
WAYPOINT_BONUS = 10.0

USE_PBRS = True
PB_GAMMA   = 0.99
PB_D0      = 0.14
PB_W_PROG  = 1.0
PB_W_SUCC  = 10.0
PB_W_HOLD  = 0.1
PB_W_CTRL  = 0.01
PB_W_OOB   = 2.0
PB_W_WP    = 0.3
PB_HOLD_MULT = 2.0
PB_K_PROG  = 20.0
PB_K_SUCC  = 50.0
PB_K_CTRL  = 0.01
PB_K_VEL   = 0.05
PB_VEL_GATE = 0.03
PB_PRECISION_GATE = 0.02
PB_K_PRECISION = 8.0

ENT_COEF_START = 0.006
ENT_DECAY_FRAC = 0.5
LR_START = 3e-4
LR_FLOOR = 5e-5

SAVE_BEST = True

ALGO = "SAC"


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
    out = {}
    for k, v in currents.items():
        out[k] = v if k.startswith("sel_") else 0.0
    return out


def drive_only(currents):
    out = {}
    for k, v in currents.items():
        out[k] = v if k.startswith("drv_") else 0.0
    return out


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


def ffp_from_currents_3d(data, site_ids, coil_axes, currents, eps=FFP_JAC_EPS, z0=0.0):
    cur_sel = selection_only(currents)
    cur_drv = drive_only(currents)
    c = np.array([0.0, 0.0, float(z0)], float)

    B0_drv = compute_B_total(c, data, site_ids, coil_axes, cur_drv)

    def Bsel(p):
        return compute_B_total(np.asarray(p, float), data, site_ids, coil_axes, cur_sel)

    cols = []
    for i in range(3):
        dp = np.zeros(3); dp[i] = eps
        cols.append((Bsel(c + dp) - Bsel(c - dp)) / (2.0 * eps))
    J = np.column_stack(cols)
    JTJ = J.T @ J
    rhs = -(J.T @ B0_drv)
    off = np.linalg.solve(JTJ + 1e-10 * np.eye(3), rhs)

    for k in range(3):
        off[k] = float(np.clip(off[k], -FFP_XY_CLIP, FFP_XY_CLIP))
    xyz = np.array([off[0], off[1], float(z0) + off[2]], float)
    B_at = compute_B_total(xyz, data, site_ids, coil_axes, currents)
    return xyz.astype(float), B_at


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

    stokes_c = 6.0 * np.pi * ETA * PARTICLE_RADIUS
    F_drag = -stokes_c * ball_vel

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


class MPIScannerEnv(gym.Env):
    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    def __init__(self, render_mode="none", frame_skip=2, max_steps=300, drive_current_max=240.0,
                 start_xy=None, target_xy=None, random_start=None):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.drive_current_max = float(drive_current_max)

        def _to3(v, zdef):
            v = np.asarray(v, dtype=float)
            return v if v.shape[0] == 3 else np.array([v[0], v[1], zdef], dtype=float)
        self.start_xy = _to3(FIXED_START_XY if start_xy is None else start_xy, WORKSPACE_CENTER_Z)
        self.random_start = bool(RANDOM_START if random_start is None else random_start)
        self.cur_radius_max = float(CURR_RADIUS_START if CURRICULUM else START_RADIUS_MAX)
        self.cur_spawn_min = float(SPAWN_MIN_START if CURRICULUM else SPAWN_MIN_DIST)
        self.cur_thresh     = float(CURR_THRESH_START if CURRICULUM else TARGET_THRESH)
        _tgt = TARGET_XY if target_xy is None else target_xy
        self.target_override = None if _tgt is None else _to3(_tgt, TARGET_Z)

        self.model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        self.sphere_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")

        if self.target_override is not None:
            self.model.body_pos[self.target_body_id][0] = float(self.target_override[0])
            self.model.body_pos[self.target_body_id][1] = float(self.target_override[1])
            self.model.body_pos[self.target_body_id][2] = float(self.target_override[2])
        self.rx_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rx_ring")

        self.sphere_mass = float(self.model.body_mass[self.sphere_body_id])

        self.sphere_base_xy = self.model.body_pos[self.sphere_body_id][:2].copy()
        self.sphere_base_z = float(self.model.body_pos[self.sphere_body_id][2])

        self.j_sx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_x")
        self.j_sy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_y")
        self.qadr_sx = int(self.model.jnt_qposadr[self.j_sx])
        self.qadr_sy = int(self.model.jnt_qposadr[self.j_sy])
        self.dof_sx = int(self.model.jnt_dofadr[self.j_sx])
        self.j_sz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_z")
        self.qadr_sz = int(self.model.jnt_qposadr[self.j_sz])
        self.dof_sz = int(self.model.jnt_dofadr[self.j_sz])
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

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        obs_dim = 3 + 3 + 3 + 3 + 1 + 3 + 3 + 1
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.viewer = None

        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.I_drive_z = 0.0

        self.ffp_xy = np.zeros(3, dtype=float)
        self.ffp_vis = np.zeros(3, dtype=float)

        self.prev_flux = 0.0
        self.prev_t = 0.0
        self.u_rx = 0.0

        self.steps = 0
        self._target_xy = np.zeros(3, dtype=float)
        self._prev_dist = None
        self._prev_action = np.zeros(3, dtype=float)

        self._waypoints = np.zeros((1, 3), dtype=float)
        self._wp_idx = 0
        self._wp_reached = np.zeros(1, dtype=bool)
        self._prev_wp_dist = None

        self.wp_marker_adr = []
        i = 0
        while True:
            jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wp{i}_slide_x")
            jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wp{i}_slide_y")
            jz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"wp{i}_slide_z")
            if jx < 0 or jy < 0 or jz < 0:
                break
            self.wp_marker_adr.append((
                int(self.model.jnt_qposadr[jx]),
                int(self.model.jnt_qposadr[jy]),
                int(self.model.jnt_qposadr[jz]),
            ))
            i += 1

        mujoco.mj_forward(self.model, self.data)

    def _currents_from_action(self, action):
        ax = float(np.clip(action[0], -1.0, 1.0))
        ay = float(np.clip(action[1], -1.0, 1.0))
        az = float(np.clip(action[2], -1.0, 1.0))
        self.I_drive_x = ax * self.drive_current_max
        self.I_drive_y = ay * self.drive_current_max
        self.I_drive_z = az * self.drive_current_max

        currents = {
            "sel_x_neg": +I_SEL_X, "sel_x_pos": -I_SEL_X,
            "sel_y_neg": +I_SEL_Y, "sel_y_pos": -I_SEL_Y,
            "sel_z_neg": +I_SEL_Z, "sel_z_pos": -I_SEL_Z,
            "drv_x_neg": self.I_drive_x, "drv_x_pos": self.I_drive_x,
            "drv_y_neg": self.I_drive_y, "drv_y_pos": self.I_drive_y,
            "drv_z_neg": self.I_drive_z, "drv_z_pos": self.I_drive_z,
        }
        return currents

    def _get_ball_state(self):
        p = self.data.xpos[self.sphere_body_id]
        pos = np.array([float(p[0]), float(p[1]), float(p[2])], dtype=float)
        vel = np.array([
            float(self.data.qvel[self.dof_sx]),
            float(self.data.qvel[self.dof_sy]),
            float(self.data.qvel[self.dof_sz]),
        ], dtype=float)
        return pos, vel

    def _get_target_xy(self):
        p = self.data.xpos[self.target_body_id]
        return np.array([float(p[0]), float(p[1]), float(p[2])], dtype=float)

    def _build_waypoints(self, start_xy, target_xy):
        start = np.asarray(start_xy, dtype=float)
        target = np.asarray(target_xy, dtype=float)
        pts = []
        dist = float(np.linalg.norm(target - start))
        n = int(np.clip(round(dist / WAYPOINT_SPACING) - 1, 0, MAX_WAYPOINTS))
        for k in range(1, n + 1):
            frac = (k * WAYPOINT_SPACING) / dist if dist > 1e-9 else 1.0
            pts.append(start + frac * (target - start))
        pts.append(target)
        return np.array(pts, dtype=float)

    def _place_waypoint_markers(self):
        if not self.wp_marker_adr:
            return
        n_inter = max(0, len(self._waypoints) - 1)
        for i, (qx, qy, qz) in enumerate(self.wp_marker_adr):
            if i < n_inter:
                self.data.qpos[qx] = float(self._waypoints[i][0])
                self.data.qpos[qy] = float(self._waypoints[i][1])
                self.data.qpos[qz] = float(self._waypoints[i][2])
            else:
                self.data.qpos[qx] = 10.0
                self.data.qpos[qy] = 10.0
                self.data.qpos[qz] = 10.0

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

        next_wp = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
        rel_wp = next_wp - ball_xy
        n_inter = max(1, len(self._waypoints) - 1)
        remaining_frac = float(np.sum(~self._wp_reached[:-1])) / n_inter

        obs = np.array([
            ball_xy[0], ball_xy[1], ball_xy[2],
            ball_v[0], ball_v[1], ball_v[2],
            self.ffp_vis[0], self.ffp_vis[1], self.ffp_vis[2],
            rel[0], rel[1], rel[2],
            self.u_rx,
            self.I_drive_x / self.drive_current_max,
            self.I_drive_y / self.drive_current_max,
            self.I_drive_z / self.drive_current_max,
            rel_wp[0], rel_wp[1], rel_wp[2],
            remaining_frac,
        ], dtype=np.float32)
        return obs

    def _sample_random_start(self, target_xy):
        wall = MAZE_LIMIT - 0.02
        tgt = np.asarray(target_xy, dtype=float)
        dmin = float(getattr(self, "cur_spawn_min", SPAWN_MIN_DIST))
        dmax = float(SPAWN_FAR_MAX)
        dmin = min(dmin, dmax - 1e-3)
        for _ in range(400):
            d = self.np_random.normal(size=3)
            n = float(np.linalg.norm(d))
            if n < 1e-9:
                continue
            d /= n
            u = self.np_random.uniform(0.0, 1.0)
            r = (dmin**3 + u * (dmax**3 - dmin**3)) ** (1.0 / 3.0)
            p = tgt + r * d
            p[2] = float(np.clip(p[2], START_Z_MIN, START_Z_MAX))
            if np.linalg.norm(p - tgt) < dmin:
                continue
            if abs(p[0]) > wall or abs(p[1]) > wall:
                continue
            return p
        return np.asarray(self.start_xy, dtype=float)

    def _sample_spawn_near_target_not_success(self, target_xy):
        for _ in range(200):
            dx = float(self.np_random.uniform(-SPAWN_MAX_DIST, SPAWN_MAX_DIST))
            dy = float(self.np_random.uniform(-SPAWN_MAX_DIST, SPAWN_MAX_DIST))
            d = float(np.hypot(dx, dy))
            if d < SPAWN_MIN_DIST or d > SPAWN_MAX_DIST:
                continue
            x = float(target_xy[0] + dx)
            y = float(target_xy[1] + dy)

            x = float(np.clip(x, -MAZE_LIMIT + SPAWN_MARGIN, MAZE_LIMIT - SPAWN_MARGIN))
            y = float(np.clip(y, -MAZE_LIMIT + SPAWN_MARGIN, MAZE_LIMIT - SPAWN_MARGIN))

            if float(np.hypot(x - target_xy[0], y - target_xy[1])) >= SPAWN_MIN_DIST:
                return x, y

        return float(target_xy[0] + SPAWN_MIN_DIST), float(target_xy[1])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)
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

        zero_currents = self._currents_from_action(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        ffp_cmd, _ = ffp_from_currents_3d(self.data, self.site_ids, self.coil_axes, zero_currents, z0=WORKSPACE_CENTER_Z)

        SPHERE_WALL_MARGIN = 0.02
        if self.random_start:
            start_xyz = self._sample_random_start(self._target_xy)
        elif USE_FFP_START:
            start_xyz = ffp_cmd
        else:
            start_xyz = np.asarray(self.start_xy, dtype=float)
        spawn_world_x = float(np.clip(start_xyz[0], -MAZE_LIMIT + SPHERE_WALL_MARGIN, MAZE_LIMIT - SPHERE_WALL_MARGIN))
        spawn_world_y = float(np.clip(start_xyz[1], -MAZE_LIMIT + SPHERE_WALL_MARGIN, MAZE_LIMIT - SPHERE_WALL_MARGIN))
        spawn_world_z = float(start_xyz[2])

        self.data.qpos[self.qadr_sx] = spawn_world_x - float(self.sphere_base_xy[0])
        self.data.qpos[self.qadr_sy] = spawn_world_y - float(self.sphere_base_xy[1])
        self.data.qpos[self.qadr_sz] = spawn_world_z - float(self.sphere_base_z)
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self.prev_flux = 0.0
        self.prev_t = float(self.data.time)
        self.u_rx = 0.0
        self.steps = 0

        currents = self._currents_from_action(np.array([0.0, 0.0, 0.0], dtype=np.float32))

        self.ffp_xy = ffp_cmd.copy()
        self.ffp_vis = ffp_cmd.copy()

        self._compute_rx_signal(currents)

        ball_xy, _ = self._get_ball_state()

        self._waypoints = self._build_waypoints(ball_xy, self._target_xy)
        self._wp_reached = np.zeros(len(self._waypoints), dtype=bool)
        self._wp_idx = 0

        while (self._wp_idx < len(self._waypoints) - 1 and
               float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy)) < WAYPOINT_THRESH):
            self._wp_reached[self._wp_idx] = True
            self._wp_idx += 1

        self._place_waypoint_markers()
        mujoco.mj_forward(self.model, self.data)

        self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy))
        self._prev_dist = float(np.linalg.norm(self._target_xy - ball_xy))
        self._phi_wp_prev = 0.0
        self._prev_action[:] = 0.0

        return self._obs(), {}

    def step(self, action):
        self.steps += 1
        action = np.asarray(action, dtype=np.float32)
        currents = self._currents_from_action(action)

        ffp_cmd, B_ffp = ffp_from_currents_3d(self.data, self.site_ids, self.coil_axes, currents, z0=WORKSPACE_CENTER_Z)
        self.ffp_xy = ffp_cmd.copy()
        self.ffp_vis = (1.0 - FFP_SMOOTH_ALPHA) * self.ffp_vis + FFP_SMOOTH_ALPHA * self.ffp_xy

        for _ in range(self.frame_skip):
            ball_pos_pre = self.data.xpos[self.sphere_body_id].copy()
            ball_vel_pre = np.array([
                float(self.data.qvel[self.dof_sx]),
                float(self.data.qvel[self.dof_sy]),
                float(self.data.qvel[self.dof_sz]),
            ], dtype=float)

            F, _ = compute_magnetic_force(
                ball_pos_pre, ball_vel_pre, self.sphere_mass,
                self.data, self.site_ids, self.coil_axes, currents
            )

            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_sx] = float(F[0])
            self.data.qfrc_applied[self.dof_sy] = float(F[1])
            self.data.qfrc_applied[self.dof_sz] = float(F[2])

            mujoco.mj_step(self.model, self.data)

        self.data.qpos[self.qadr_x] = float(self.ffp_vis[0])
        self.data.qpos[self.qadr_y] = float(self.ffp_vis[1])
        self.data.qpos[self.qadr_z] = float(self.ffp_vis[2])
        self._place_waypoint_markers()
        mujoco.mj_forward(self.model, self.data)

        self._compute_rx_signal(currents)

        ball_xy, ball_v = self._get_ball_state()
        dist = float(np.linalg.norm(self._target_xy - ball_xy))

        out_of_bounds = ((abs(ball_xy[0]) > MAZE_LIMIT) or (abs(ball_xy[1]) > MAZE_LIMIT)
                         or (abs(ball_xy[2]) > MAZE_LIMIT))
        success = dist < float(self.cur_thresh)
        timeout = self.steps >= self.max_steps

        cur_wp = self._waypoints[self._wp_idx]
        dist_wp = float(np.linalg.norm(cur_wp - ball_xy))

        progress_wp = float(self._prev_wp_dist - dist_wp)
        self._prev_wp_dist = dist_wp

        waypoint_bonus = 0.0
        is_final = (self._wp_idx == len(self._waypoints) - 1)
        if (not is_final) and (not self._wp_reached[self._wp_idx]) and (dist_wp < WAYPOINT_THRESH):
            self._wp_reached[self._wp_idx] = True
            waypoint_bonus = WAYPOINT_BONUS
            self._wp_idx += 1
            self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy))

        progress = float(self._prev_dist - dist)
        self._prev_dist = dist

        act_pen = float(np.dot(action, action))
        smooth_pen = float(np.sum((action.astype(float) - self._prev_action) ** 2))
        self._prev_action = action.astype(float).copy()
        vel_pen = float(np.dot(ball_v, ball_v))

        if USE_PBRS:
            phi_prev = -float(self._prev_dist) / PB_D0
            phi_next = -dist / PB_D0
            reward = PB_W_PROG * (PB_GAMMA * phi_next - phi_prev)

            n_wp = max(1, len(self._waypoints) - 1)
            if (not is_final) and (dist_wp < WAYPOINT_THRESH) and (not self._wp_reached[self._wp_idx]):
                self._wp_reached[self._wp_idx] = True
                self._wp_idx = min(self._wp_idx + 1, len(self._waypoints) - 1)
            phi_wp_prev = getattr(self, "_phi_wp_prev", 0.0)
            phi_wp_next = float(np.sum(self._wp_reached[:-1])) / n_wp
            reward += PB_W_WP * (PB_GAMMA * phi_wp_next - phi_wp_prev)
            self._phi_wp_prev = phi_wp_next

            if success:
                reward += PB_W_SUCC

            R_hold = PB_HOLD_MULT * float(self.cur_thresh)
            if dist < R_hold:
                reward -= PB_W_HOLD * float(np.linalg.norm(ball_v))

            reward -= PB_W_CTRL * (act_pen / 3.0)

            if out_of_bounds:
                reward -= PB_W_OOB

            self._prev_dist = dist
        else:
            reward = 10.0 * progress_wp
            reward += waypoint_bonus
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
            "dist_waypoint": dist_wp,
            "waypoint_idx": int(self._wp_idx),
            "waypoints_reached": int(np.sum(self._wp_reached[:-1])),
            "n_intermediate": int(len(self._waypoints) - 1),
            "curr_radius": float(self.cur_radius_max),
            "curr_thresh": float(self.cur_thresh),
            "success": success,
            "out_of_bounds": out_of_bounds,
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
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            try:
                self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_SITES] = 0
            except Exception:
                pass
        try:
            self.viewer.sync()
        except Exception:
            self.viewer = None

    def close(self):
        if getattr(self, "viewer", None) is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
            self.viewer = None
        if getattr(self, "renderer", None) is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
            self.renderer = None


def make_env(render_mode, frameskip, maxsteps, drive_max):
    def _thunk():
        return MPIScannerEnv(render_mode=render_mode, frame_skip=frameskip, max_steps=maxsteps, drive_current_max=drive_max)
    return _thunk


def train_ppo(total_timesteps, log_dir, frameskip, maxsteps, drive_max, seed, save_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.callbacks import BaseCallback

    os.makedirs(log_dir, exist_ok=True)

    env = DummyVecEnv([make_env("none", frameskip, maxsteps, drive_max)])
    env = VecMonitor(env)

    class PrintAndLogCallback(BaseCallback):
        def __init__(self, print_every_steps=5000, total_timesteps=1, save_path="model.zip"):
            super().__init__()
            self.print_every_steps = int(print_every_steps)
            self.total_timesteps = int(total_timesteps)
            self.save_path = save_path
            self.best_success = -1.0
            self.last_print = 0
            self.last_time = time.time()
            self.ep_success = []
            self.ep_dist_end = []
            self.ep_wp = []
            self._eps_at_last_promo = 0

        def _set_curriculum(self, radius, thresh):
            try:
                self.training_env.set_attr("cur_radius_max", float(radius))
                self.training_env.set_attr("cur_thresh", float(thresh))
            except Exception:
                pass

        def _maybe_promote(self):
            if not CURRICULUM:
                return
            n_eps = len(self.ep_success)
            if (n_eps - self._eps_at_last_promo) < CURR_MIN_EPISODES:
                return
            recent = float(np.mean(self.ep_success[-50:])) if n_eps >= 1 else 0.0
            if recent < CURR_PROMOTE_AT:
                return
            try:
                rad = float(self.training_env.get_attr("cur_radius_max")[0])
                thr = float(self.training_env.get_attr("cur_thresh")[0])
            except Exception:
                return
            if rad >= START_RADIUS_MAX and thr <= TARGET_THRESH:
                return
            rad = min(START_RADIUS_MAX, rad + CURR_RADIUS_STEP)
            thr = max(TARGET_THRESH, thr - CURR_THRESH_STEP)
            self._set_curriculum(rad, thr)
            self._eps_at_last_promo = n_eps
            print(f"[curriculum] success={recent:.2f} -> promote: shell={rad:.3f} m, thresh={thr:.3f} m", flush=True)

        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            dones = self.locals.get("dones", None)

            frac = min(1.0, self.num_timesteps / max(1, self.total_timesteps))
            if CURRICULUM:
                cf = min(1.0, frac / SPAWN_MIN_CURR_FRAC)
                sm = SPAWN_MIN_START + cf * (SPAWN_MIN_DIST - SPAWN_MIN_START)
                try:
                    self.training_env.set_attr("cur_spawn_min", float(sm))
                except Exception:
                    pass
            if type(self.model).__name__ == "PPO":
                try:
                    self.model.ent_coef = float(ENT_COEF_START * max(0.0, 1.0 - frac / ENT_DECAY_FRAC))
                except Exception:
                    pass

            if infos:
                for info in infos:
                    if isinstance(info, dict) and "dist" in info:
                        self.logger.record("custom/dist", float(info["dist"]))
                        self.logger.record("custom/u_rx", float(info.get("u_rx", 0.0)))
                        self.logger.record("custom/B_ffp_norm", float(info.get("|B@FFP|", 0.0)))

            if dones is not None and infos:
                for d, info in zip(dones, infos):
                    if d and isinstance(info, dict):
                        self.ep_success.append(1.0 if info.get("success", False) else 0.0)
                        self.ep_dist_end.append(float(info.get("dist", np.nan)))
                        self.ep_wp.append(float(info.get("waypoints_reached", 0)))

            if len(self.ep_success) > 0:
                self.logger.record("custom/success_rate_50", float(np.mean(self.ep_success[-50:])))
                if SAVE_BEST and len(self.ep_success) >= 50:
                    roll = float(np.mean(self.ep_success[-50:]))
                    if roll > self.best_success:
                        self.best_success = roll
                        self.model.save(self.save_path.replace(".zip", "") + "_best.zip")
                        self.logger.record("custom/best_success_50", roll)
                self.logger.record("custom/final_dist_50", float(np.nanmean(self.ep_dist_end[-50:])))
            if len(self.ep_wp) > 0:
                self.logger.record("custom/waypoints_reached_50", float(np.mean(self.ep_wp[-50:])))

            try:
                self.logger.record("custom/curr_radius", float(self.training_env.get_attr("cur_radius_max")[0]))
                self.logger.record("custom/curr_thresh", float(self.training_env.get_attr("cur_thresh")[0]))
            except Exception:
                pass
            self._maybe_promote()

            if (self.num_timesteps - self.last_print) >= self.print_every_steps:
                now = time.time()
                dt = max(1e-9, now - self.last_time)
                sps = float(self.print_every_steps) / dt
                self.last_time = now
                self.last_print = self.num_timesteps

                succ_rate = float(np.mean(self.ep_success[-50:])) if len(self.ep_success) > 0 else 0.0
                dist_mean = float(np.nanmean(self.ep_dist_end[-50:])) if len(self.ep_dist_end) > 0 else float("nan")
                wp_mean = float(np.mean(self.ep_wp[-50:])) if len(self.ep_wp) > 0 else 0.0

                flag = "  <-- TARGET MET" if succ_rate >= 0.70 else ""
                try:
                    _rad = float(self.training_env.get_attr("cur_radius_max")[0])
                    _thr = float(self.training_env.get_attr("cur_thresh")[0])
                    curr = f" shell={_rad:.3f} thr={_thr:.3f}"
                except Exception:
                    curr = ""
                print(
                    f"steps={self.num_timesteps} sps={sps:.1f} "
                    f"success_rate(50)={succ_rate:.2f} mean_final_dist(50)={dist_mean:.3f} "
                    f"waypoints(50)={wp_mean:.2f}{curr}{flag}",
                    flush=True
                )

            return True

    if ALGO.upper() == "SAC":
        from stable_baselines3 import SAC
        model = SAC(
            "MlpPolicy", env, verbose=1, seed=seed,
            learning_rate=3e-4, buffer_size=300000, batch_size=256,
            gamma=0.99, tau=0.005, ent_coef="auto",
            learning_starts=1000, train_freq=1, gradient_steps=1,
            tensorboard_log=log_dir, device="auto",
        )
    else:
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            seed=seed,
            n_steps=256,
            batch_size=256,
            gae_lambda=0.95,
            gamma=0.99,
            n_epochs=5,
            learning_rate=lambda pr: LR_FLOOR + (LR_START - LR_FLOOR) * pr,
            clip_range=0.2,
            ent_coef=ENT_COEF_START,
            vf_coef=0.7,
            clip_range_vf=0.2,
            max_grad_norm=0.5,
            tensorboard_log=log_dir,
            device="auto",
        )

    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)

    cb = PrintAndLogCallback(print_every_steps=5000, total_timesteps=int(total_timesteps), save_path=save_path)

    try:
        model.learn(total_timesteps=int(total_timesteps), callback=cb, progress_bar=True)
    except KeyboardInterrupt:
        print("KeyboardInterrupt: saving current model...", flush=True)
    finally:
        model.save(save_path)
        env.close()
        print(f"saved_model={save_path}", flush=True)


def record_ppo(model_path, frameskip, maxsteps, drive_max,
               out_path="episode.mp4", width=960, height=720,
               video_fps=30, n_episodes=1, topdown=True):
    from stable_baselines3 import PPO
    try:
        import imageio
    except ImportError:
        raise SystemExit("Recording needs imageio: pip install imageio imageio-ffmpeg")

    print(f"\nLoading model: {model_path}", flush=True)
    model = PPO.load(model_path, device="cpu")
    env = MPIScannerEnv(render_mode="none", frame_skip=frameskip,
                        max_steps=maxsteps, drive_current_max=drive_max)

    renderer = mujoco.Renderer(env.model, height, width)

    scene_opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(scene_opt)
    try:
        scene_opt.sitegroup[:] = 0
    except Exception:
        pass

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    if topdown:
        cam.lookat[:] = [0.0, 0.0, 0.0]
        cam.distance = 0.55
        cam.azimuth = 90.0
        cam.elevation = -89.0
    else:
        cam.lookat[:] = [0.0, 0.0, 0.0]
        cam.distance = 0.6
        cam.azimuth = 120.0
        cam.elevation = -35.0

    def grab():
        renderer.update_scene(env.data, camera=cam, scene_option=scene_opt)
        return renderer.render()

    frames = []
    results = []
    try:
        for ep in range(1, n_episodes + 1):
            obs, _ = env.reset()
            b0, _ = env._get_ball_state()
            frames.append(grab())
            steps = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                frames.append(grab())
                if terminated or truncated:
                    break
            for _ in range(int(video_fps)):
                frames.append(frames[-1])
            ok = bool(info.get("success", False))
            results.append(ok)
            print(f"  episode {ep}: {'SUCCESS' if ok else 'FAILED '}  "
                  f"start=({b0[0]:+.3f},{b0[1]:+.3f})  steps={steps}  "
                  f"final_dist={info.get('dist', float('nan')):.4f} m", flush=True)
    finally:
        try:
            renderer.close()
        except Exception:
            pass
        env.close()

    imageio.mimsave(out_path, frames, fps=video_fps, quality=8, macro_block_size=1)
    dur = len(frames) / float(video_fps)
    rate = (100.0 * sum(results) / len(results)) if results else 0.0
    print(f"\nwrote {out_path}  ({len(frames)} frames, {dur:.1f}s @ {video_fps}fps, "
          f"{width}x{height})  success {sum(results)}/{len(results)} = {rate:.0f}%", flush=True)
    return out_path


def record_pid(frameskip, maxsteps, drive_max, out_path="pid_episode.mp4",
               width=960, height=720, video_fps=30, n_episodes=6,
               kp=30.0, ki=40.0, kd=8.0, topdown=False):
    try:
        import imageio
    except ImportError:
        raise SystemExit("Recording needs imageio: pip install imageio imageio-ffmpeg")

    env = MPIScannerEnv(render_mode="none", frame_skip=frameskip,
                        max_steps=maxsteps, drive_current_max=drive_max)
    env.cur_radius_max = START_RADIUS_MAX
    env.cur_thresh     = TARGET_THRESH
    dt = frameskip * env.model.opt.timestep
    sign = np.array([+1.0, +1.0, -1.0])

    renderer = mujoco.Renderer(env.model, height, width)
    scene_opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(scene_opt)
    try:
        scene_opt.sitegroup[:] = 0
    except Exception:
        pass
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    if topdown:
        cam.lookat[:] = [0.0, 0.0, 0.0]; cam.distance = 0.55; cam.azimuth = 90.0; cam.elevation = -89.0
    else:
        cam.lookat[:] = [0.0, 0.0, 0.0]; cam.distance = 0.6; cam.azimuth = 120.0; cam.elevation = -35.0

    def grab():
        renderer.update_scene(env.data, camera=cam, scene_option=scene_opt)
        return renderer.render()

    frames = []; results = []
    try:
        for ep in range(1, n_episodes + 1):
            env.reset(seed=200 + ep)
            b0, _ = env._get_ball_state()
            integ = np.zeros(3); frames.append(grab()); steps = 0
            info = {"success": False, "dist": float("nan")}
            while True:
                b, v = env._get_ball_state()
                rel = env._target_xy - b
                integ = np.clip(integ + rel * dt, -0.5, 0.5)
                a = np.clip(sign * (kp * rel + ki * integ - kd * v), -1.0, 1.0).astype(np.float32)
                obs, r, term, trunc, info = env.step(a)
                steps += 1; frames.append(grab())
                if term or trunc:
                    break
            for _ in range(int(video_fps)):
                frames.append(frames[-1])
            ok = bool(info.get("success", False)); results.append(ok)
            print(f"  PID episode {ep}: {'SUCCESS' if ok else 'FAILED '}  "
                  f"start_dist={np.linalg.norm(env._target_xy - b0)*100:.1f}cm  steps={steps}  "
                  f"final_dist={info.get('dist', float('nan')):.4f} m", flush=True)
    finally:
        try:
            renderer.close()
        except Exception:
            pass
        env.close()

    imageio.mimsave(out_path, frames, fps=video_fps, quality=8, macro_block_size=1)
    rate = (100.0 * sum(results) / len(results)) if results else 0.0
    print(f"\nwrote {out_path}  ({len(frames)} frames, {len(frames)/video_fps:.1f}s @ {video_fps}fps)"
          f"  PID success {sum(results)}/{len(results)} = {rate:.0f}%", flush=True)
    return out_path


def evaluate_pid(frameskip, maxsteps, drive_max, n_episodes=50,
                 kp=30.0, ki=40.0, kd=8.0, seed0=200):
    env = MPIScannerEnv(render_mode="none", frame_skip=frameskip,
                        max_steps=maxsteps, drive_current_max=drive_max)
    env.cur_radius_max = START_RADIUS_MAX
    env.cur_thresh     = TARGET_THRESH
    dt = frameskip * env.model.opt.timestep
    sign = np.array([+1.0, +1.0, -1.0])

    succ = 0; finals = []; steps_hit = []
    for s in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + s)
        integ = np.zeros(3)
        info = {"success": False, "dist": float("nan")}
        for t in range(maxsteps):
            b, v = env._get_ball_state()
            rel = env._target_xy - b
            integ = np.clip(integ + rel * dt, -0.5, 0.5)
            u = kp * rel + ki * integ - kd * v
            a = np.clip(sign * u, -1.0, 1.0).astype(np.float32)
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        succ += int(info["success"])
        finals.append(info["dist"])
        if info["success"]:
            steps_hit.append(t + 1)
    env.close()

    sr = 100.0 * succ / n_episodes
    print("\n==================== PID BASELINE (3D) ====================")
    print(f"  gains         : Kp={kp}  Ki={ki}  Kd={kd}  (per-axis sign +,+,-)")
    print(f"  episodes      : {n_episodes}  (final-stage: shell={START_RADIUS_MAX} m, thresh={TARGET_THRESH} m)")
    print(f"  success rate  : {succ}/{n_episodes} = {sr:.0f}%")
    print(f"  mean final dist: {np.mean(finals):.4f} m")
    if steps_hit:
        print(f"  mean steps to target (successes): {np.mean(steps_hit):.0f}")
    print("==========================================================")
    print("  Compare vs RL: run --play or read success_rate(50) from training.")
    return sr


def _spawn_at_distance(env, target, d, rng):
    for _ in range(80):
        u = rng.normal(size=3); u /= (np.linalg.norm(u) + 1e-9)
        p = np.asarray(target, float) + d * u
        if abs(p[0]) < 0.16 and abs(p[1]) < 0.16 and 0.02 < p[2] < 0.20:
            return p
    return np.asarray(target, float) + d * np.array([1.0, 0.0, 0.0])


def distance_sweep(frameskip, maxsteps, drive_max, model_path=None,
                   n_per_bin=15, kp=30.0, ki=40.0, kd=8.0):
    env = MPIScannerEnv(render_mode="none", frame_skip=frameskip,
                        max_steps=maxsteps, drive_current_max=drive_max)
    env.cur_thresh = TARGET_THRESH
    target = np.array([TARGET_XY[0], TARGET_XY[1], TARGET_Z], float)
    dt = frameskip * env.model.opt.timestep
    sign = np.array([+1.0, +1.0, -1.0])

    model = None
    if model_path:
        try:
            from stable_baselines3 import PPO
            model = PPO.load(model_path, device="cpu")
            print(f"Loaded RL model: {model_path}")
        except Exception as e:
            print(f"(could not load RL model '{model_path}': {e} -- PID only)")

    def run_episode(controller, dist, seed):
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        env._target_xy = target
        p = _spawn_at_distance(env, target, dist, rng)
        env.data.qpos[env.qadr_sx] = p[0] - env.sphere_base_xy[0]
        env.data.qpos[env.qadr_sy] = p[1] - env.sphere_base_xy[1]
        env.data.qpos[env.qadr_sz] = p[2] - env.sphere_base_z
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
        obs = env._obs()
        integ = np.zeros(3); info = {"success": False}
        for t in range(maxsteps):
            if controller == "pid":
                b, v = env._get_ball_state(); rel = target - b
                integ = np.clip(integ + rel * dt, -0.5, 0.5)
                a = np.clip(sign * (kp * rel + ki * integ - kd * v), -1, 1).astype(np.float32)
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        return int(info["success"])

    bins = [0.010, 0.020, 0.030, 0.040, 0.060, 0.080, 0.100, 0.120]
    print("\n============ DISTANCE SWEEP: PID vs RL (240 A) ============")
    header = " dist(mm) |  PID  " + ("|  RL   " if model else "")
    print(header); print(" " + "-" * (len(header) - 1))
    for d in bins:
        pid_sr = np.mean([run_episode("pid", d, 500 + i) for i in range(n_per_bin)])
        row = f"   {d*1000:5.0f}  | {pid_sr*100:4.0f}% "
        if model:
            rl_sr = np.mean([run_episode("rl", d, 500 + i) for i in range(n_per_bin)])
            row += f"| {rl_sr*100:4.0f}%"
        print(row)
    print("==========================================================")
    env.close()


def play_ppo(model_path, frameskip, maxsteps, drive_max):
    import time
    from stable_baselines3 import PPO

    STEP_DT     = frameskip * DT
    HOLD_AT_END = 3.0

    print(f"\nLoading model: {model_path}", flush=True)
    from stable_baselines3 import SAC
    model = SAC.load(model_path)
    env = MPIScannerEnv(render_mode="human", frame_skip=frameskip,
                        max_steps=maxsteps, drive_current_max=drive_max)
    episode_num = 0

    try:
        while True:
            episode_num += 1
            step_count = 0
            print(f"\n{'='*55}\nEPISODE {episode_num} STARTING", flush=True)
            obs, _ = env.reset()
            env.render()
            time.sleep(0.4)

            while True:
                if env.viewer is not None and not env.viewer.is_running():
                    env.close()
                    return
                t0 = time.perf_counter()
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                step_count += 1
                env.render()
                elapsed = time.perf_counter() - t0
                wait = STEP_DT - elapsed
                if wait > 0:
                    time.sleep(wait)
                if terminated or truncated:
                    success = info.get("success", False)
                    dist    = info.get("dist", 0.0)
                    print(f"EPISODE {episode_num}  "
                          f"{'✅ SUCCESS' if success else '❌ FAILED'}  "
                          f"steps={step_count}  dist={dist:.4f}m", flush=True)
                    hold = time.perf_counter() + HOLD_AT_END
                    while time.perf_counter() < hold:
                        env.render()
                        time.sleep(0.05)
                    break

            print("Run another episode? (y/n): ", end="", flush=True)
            try:
                if input().strip().lower() != "y":
                    break
            except EOFError:
                break
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


def record_video(model_path, frameskip, maxsteps, drive_max,
                 total_steps=100_000, output_path="full_simulation.mp4",
                 width=640, height=480, fps=30, speed=3):
    import time

    try:
        import cv2
    except ImportError:
        print("ERROR: opencv-python not installed.", flush=True)
        print("Fix:   pip install opencv-python", flush=True)
        return

    from stable_baselines3 import PPO

    print("=" * 60, flush=True)
    print(f"Recording {total_steps:,} steps to: {output_path}", flush=True)
    print(f"Resolution: {width}×{height}  |  FPS: {fps}  |  Speed: {speed}x", flush=True)
    est_frames = max(1, int(total_steps / max(1, speed)))
    est_vid_min = est_frames / float(fps) / 60.0
    est_render_min = total_steps / 40.0 / 60.0
    print(f"Estimated video duration: ~{est_vid_min:.1f} min ({est_frames:,} frames)", flush=True)
    print(f"Estimated render time:    ~{est_render_min:.0f} min", flush=True)
    print("=" * 60, flush=True)

    model = PPO.load(model_path)

    env = MPIScannerEnv(
        render_mode="none",
        frame_skip=frameskip,
        max_steps=maxsteps,
        drive_current_max=drive_max,
    )

    renderer = mujoco.Renderer(env.model, height=height, width=width)
    camera   = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type      = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance  = 0.85
    camera.azimuth   = 180
    camera.elevation = -55
    camera.lookat[0] = 0.5 * float(TARGET_XY[0])
    camera.lookat[1] = 0.5 * float(TARGET_XY[1])
    camera.lookat[2] = 0.05

    def grab_frame():
        renderer.update_scene(env.data, camera=camera)
        rgb = renderer.render()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def draw_overlay(frame, step_total, ep_num, ep_step,
                     dist, success, failed, successes, total_eps):
        h, w = frame.shape[:2]

        cv2.putText(frame, f"Episode {ep_num}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.putText(frame, f"Step (ep): {ep_step}   Total: {step_total:,}",
            (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1)
        cv2.putText(frame, f"Dist to target: {dist:.4f} m  (goal < 0.02 m)",
            (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1)

        bx, by, bw, bh = 10, 84, w - 20, 10
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (50,50,50), -1)
        fill = int(bw * min(step_total / total_steps, 1.0))
        cv2.rectangle(frame, (bx, by), (bx+fill, by+bh), (50,200,100), -1)
        pct = step_total / total_steps * 100
        cv2.putText(frame, f"{pct:.1f}% of {total_steps//1000}K steps",
            (bx + bw//2 - 55, by + bh + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180,180,180), 1)

        rate = successes / total_eps * 100 if total_eps > 0 else 0.0
        cv2.putText(frame,
            f"Success: {successes}/{total_eps} = {rate:.1f}%",
            (w - 250, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

        if success:
            label, col = "SUCCESS", (0, 230, 0)
        elif failed:
            label, col = "FAILED", (60, 60, 255)
        else:
            label, col = "Running...", (0, 200, 255)
        cv2.putText(frame, label,
            (w - 180, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.82, col, 2)

        return frame

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"ERROR: Cannot open video writer for {output_path}", flush=True)
        env.close()
        return

    step_total  = 0
    total_eps   = 0
    successes   = 0
    total_frames= 0
    t_start     = time.perf_counter()

    print("Recording started...", flush=True)

    try:
        while step_total < total_steps:
            obs, _ = env.reset()
            total_eps  += 1
            ep_step     = 0
            ep_success  = False
            ep_failed   = False
            dist        = 0.0

            frame = grab_frame()
            frame = draw_overlay(frame, step_total, total_eps, 0,
                                 0.0, False, False, successes, total_eps)
            writer.write(frame)
            total_frames += 1

            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                step_total += 1
                ep_step    += 1
                dist = info.get("dist", 0.0) or 0.0
                success = info.get("success", False)
                oob     = info.get("out_of_bounds", False)

                if step_total % speed == 0:
                    frame = grab_frame()
                    frame = draw_overlay(
                        frame, step_total, total_eps, ep_step, dist,
                        success,
                        (truncated and not success) or oob,
                        successes, total_eps)
                    writer.write(frame)
                    total_frames += 1

                if step_total % 5000 == 0:
                    elapsed = time.perf_counter() - t_start
                    eta = elapsed / step_total * (total_steps - step_total)
                    rate = successes / total_eps * 100 if total_eps > 0 else 0
                    print(f"  steps={step_total:,}  episodes={total_eps}"
                          f"  success_rate={rate:.1f}%"
                          f"  elapsed={elapsed/60:.1f}min"
                          f"  ETA={eta/60:.0f}min", flush=True)

                if terminated or truncated:
                    if success:
                        successes += 1
                        ep_success = True
                    else:
                        ep_failed = True

                    frame = grab_frame()
                    frame = draw_overlay(
                        frame, step_total, total_eps, ep_step, dist,
                        ep_success, ep_failed, successes, total_eps)
                    for _ in range(fps):
                        writer.write(frame)
                        total_frames += 1
                    break

                if step_total >= total_steps:
                    break

    except KeyboardInterrupt:
        print("\nStopped early by user — saving partial video...", flush=True)

    finally:
        writer.release()
        try:
            renderer.close()
        except Exception:
            pass
        env.close()

    elapsed  = time.perf_counter() - t_start
    file_mb  = os.path.getsize(output_path) / (1024 * 1024) if os.path.exists(output_path) else 0
    rate     = successes / total_eps * 100 if total_eps > 0 else 0

    print("\n" + "=" * 60, flush=True)
    print("RECORDING COMPLETE", flush=True)
    print(f"  Output        : {output_path}", flush=True)
    print(f"  File size     : {file_mb:.1f} MB", flush=True)
    print(f"  Total frames  : {total_frames:,}", flush=True)
    print(f"  Video duration: {total_frames/fps/60:.1f} min", flush=True)
    print(f"  Total steps   : {step_total:,}", flush=True)
    print(f"  Total episodes: {total_eps}", flush=True)
    print(f"  Final success : {successes}/{total_eps} = {rate:.1f}%", flush=True)
    print(f"  Render time   : {elapsed/60:.0f} min", flush=True)
    print("=" * 60, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train",     action="store_true", help="Run PPO training")
    p.add_argument("--algo", type=str, default="SAC", choices=["SAC","PPO"], help="RL algorithm")
    p.add_argument("--play",      action="store_true", help="Run in MuJoCo viewer (interactive)")
    p.add_argument("--pid",       action="store_true", help="Evaluate the classical PID baseline (no RL)")
    p.add_argument("--record_pid", action="store_true", help="Record PID-controlled episodes to an MP4 (Experiment 4 video)")
    p.add_argument("--distsweep", action="store_true", help="Success vs spawn distance, PID vs RL")
    p.add_argument("--pid_kp",    type=float, default=30.0)
    p.add_argument("--pid_ki",    type=float, default=40.0)
    p.add_argument("--pid_kd",    type=float, default=8.0)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--video",     action="store_true", help="Record all episodes to MP4 file")
    p.add_argument("--timesteps", type=int,   default=100000)
    p.add_argument("--frameskip", type=int,   default=2)
    p.add_argument("--maxsteps",  type=int,   default=500)
    p.add_argument("--drive_max", type=float, default=240.0)
    p.add_argument("--start",  type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="Fixed start position of the sphere, world coords (e.g. --start -0.02 -0.02)")
    p.add_argument("--target", type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="Target position, world coords (e.g. --target 0.015 0.010). "
                        "Must lie inside the reachable workspace (~0.03 m at 240 A).")
    p.add_argument("--random_start", dest="random_start", action="store_true", default=None,
                   help="Spawn the sphere at a random point in the reachable annulus each episode.")
    p.add_argument("--fixed_start", dest="random_start", action="store_false",
                   help="Disable random spawn; use --start / FIXED_START_XY instead.")
    p.add_argument("--seed",      type=int,   default=0)
    p.add_argument("--logdir",    type=str,   default="ppo_logs")
    p.add_argument("--save",      type=str,   default="ppo_3d_reward.zip")
    p.add_argument("--load",      type=str,   default="ppo_3d_reward.zip")
    p.add_argument("--record",    action="store_true",
                   help="Record N COMPLETE episodes (spawn -> termination) to one MP4")
    p.add_argument("--episodes",  type=int,   default=1,
                   help="How many full episodes to record with --record (default 1)")
    p.add_argument("--iso",       action="store_true",
                   help="Use an angled camera for --record instead of top-down")
    p.add_argument("--output",    type=str,   default="full_simulation.mp4",
                   help="Output video filename (default: full_simulation.mp4)")
    p.add_argument("--width",     type=int,   default=640,
                   help="Video width in pixels (default: 640)")
    p.add_argument("--height",    type=int,   default=480,
                   help="Video height in pixels (default: 480)")
    p.add_argument("--fps",       type=int,   default=30,
                   help="Video frames per second (default: 30)")
    p.add_argument("--speed",     type=int,   default=3,
                   help="Playback speed multiplier: 1=real-time, 3=3x (default: 3)")
    args = p.parse_args()
    globals()["ALGO"] = args.algo

    global FIXED_START_XY, TARGET_XY, RANDOM_START
    if args.start is not None:
        FIXED_START_XY = (float(args.start[0]), float(args.start[1]))
        if args.random_start is None:
            RANDOM_START = False
    if args.target is not None:
        TARGET_XY = (float(args.target[0]), float(args.target[1]))
    if args.random_start is not None:
        RANDOM_START = bool(args.random_start)
    print(f"[spawn] random_start={RANDOM_START}"
          + ("" if RANDOM_START else f" fixed_start={FIXED_START_XY}")
          + (f" annulus=[{START_RADIUS_MIN:.3f}, {START_RADIUS_MAX:.3f}] m" if RANDOM_START else ""))

    if TARGET_XY is not None:
        ball_reach = 0.080 * (args.drive_max / 240.0)
        t_r = float(np.hypot(TARGET_XY[0], TARGET_XY[1]))
        print(f"[workspace] target |r|={t_r:.4f} m | est. reachable ~{ball_reach:.4f} m "
              f"at drive_max={args.drive_max:.0f} A")
        if t_r > ball_reach:
            print("[workspace] WARNING: target is likely OUTSIDE the reachable workspace.\n"
                  "            Expect success_rate to stay at 0.00 regardless of training time.\n"
                  "            Move the target closer to center, or raise --drive_max.", flush=True)

    if args.train:
        train_ppo(
            total_timesteps=args.timesteps,
            log_dir=args.logdir,
            frameskip=args.frameskip,
            maxsteps=args.maxsteps,
            drive_max=args.drive_max,
            seed=args.seed,
            save_path=args.save,
        )
    elif args.distsweep:
        distance_sweep(
            frameskip=args.frameskip, maxsteps=args.maxsteps, drive_max=args.drive_max,
            model_path=args.load, n_per_bin=max(10, args.eval_episodes // 3),
            kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd,
        )
    elif args.record_pid:
        out = args.output if args.output not in ("full_simulation.mp4", "episode.mp4") else "pid_episode.mp4"
        record_pid(
            frameskip=args.frameskip, maxsteps=args.maxsteps, drive_max=args.drive_max,
            out_path=out, width=args.width, height=args.height, video_fps=args.fps,
            n_episodes=max(1, args.episodes), kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd,
            topdown=(not args.iso),
        )
    elif args.pid:
        evaluate_pid(
            frameskip=args.frameskip, maxsteps=args.maxsteps, drive_max=args.drive_max,
            n_episodes=args.eval_episodes, kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd,
        )
    elif args.play:
        play_ppo(args.load,
                 frameskip=args.frameskip,
                 maxsteps=args.maxsteps,
                 drive_max=args.drive_max)
    elif args.record:
        out = args.output if args.output != "full_simulation.mp4" else "episode.mp4"
        record_ppo(
            model_path=args.load,
            frameskip=args.frameskip,
            maxsteps=args.maxsteps,
            drive_max=args.drive_max,
            out_path=out,
            width=args.width,
            height=args.height,
            video_fps=args.fps,
            n_episodes=args.episodes,
            topdown=(not args.iso),
        )
    elif args.video:
        record_video(
            model_path=args.load,
            frameskip=args.frameskip,
            maxsteps=args.maxsteps,
            drive_max=args.drive_max,
            total_steps=args.timesteps,
            output_path=args.output,
            width=args.width,
            height=args.height,
            fps=args.fps,
            speed=args.speed,
        )
    else:
        print("Run with --train, --play, or --video", flush=True)
        print("Example: python sac_3d_far_spawn_7to14.py --play --algo SAC --load model.zip", flush=True)


if __name__ == "__main__":
    main()
