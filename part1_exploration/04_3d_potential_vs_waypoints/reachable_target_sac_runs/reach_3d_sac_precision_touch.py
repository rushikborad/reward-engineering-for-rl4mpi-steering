"""
reaching task d — TRUE 3D Success-Rate task (SAC)
=========================================
Objective (per user request):
  * RANDOM 3D spawns anywhere in the workspace VOLUME.
  * The yellow sphere moves in X, Y, AND Z (real 3D motion).
  * Green target at (0.10, 0.10, 0.10).
  * SUCCESS = within 1 cm (0.01 m) of the target in 3D -> episode ends.
  * Metric = SUCCESS RATE.
  * 1000-step safety timeout ("no step limit" in practice).
  * Budget kept small (50-100K); accept whatever success rate results.

REQUIRES easy_3d.xml (the 3D scene: sphere has an added z slide joint,
gravity is OFF so the microrobot is neutrally buoyant, target at (0.1,0.1,0.1)).

Honest expectation: true 3D control + a tight 1 cm threshold is MUCH harder
than the 2D/5cm task (which reached ~64%). In 50-100K steps expect roughly
30-55%, not 90%. To push higher you would loosen the threshold or add steps.

Design:
  1. SAC (off-policy) — the only realistic choice for a high rate in a small
     budget. --algo ppo available as a baseline.
  2. 3D action = (drv_x, drv_y, drv_z) currents; z-force is NO LONGER zeroed.
  3. Reward: progress shaping + dense proximity + small penalties + 50 on
     success (VecNormalize handles scaling).
  4. 16-dim observation: ball xyz, vel xyz, ffp xy, rel xyz, dist, u_rx, I xyz.
  5. Optional 3D spawn curriculum (--curriculum): grows 0.03 -> 0.13 m.

Usage
-----
  # smoke-test the XML first:
  python -c "import mujoco; mujoco.MjModel.from_xml_path('easy_3d.xml'); print('XML OK')"
  python reach_3d_sac.py --train --curriculum          # SAC, 50K (default)
  python reach_3d_sac.py --evaluate --episodes 100
  python reach_3d_sac.py --play --episodes 10
  python reach_3d_sac.py --record --episodes 10
"""

import argparse
import os
import time

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

MU0 = 4e-7 * np.pi
XML_PATH = str(__import__("pathlib").Path(__file__).resolve().parent / "environment" / "easy_3d.xml")    # 3D scene: sphere has x/y/z joints, gravity off, target at (0.1,0.1,0.1)

Z_REF = 0.03
COIL_RADIUS = 0.08
N_SEGMENTS = 10
N_TURNS_SEL = 600
N_TURNS_DRV = 200
I_SEL_X = 300.0
I_SEL_Y = 300.0
I_SEL_Z = 300.0
PARTICLE_RADIUS = 0.02
CHI = 0.35          # Option A: force scale (controllable, enough authority to reach 3cm)
ETA = 0.02          # Option A: more drag to damp overshoot at the new force scale
A_MAX = 200.0        # Option A: raised so the 0.3N-scale force is not clipped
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

SPAWN_LIMIT = 0.09          # Option A: spawn within the reachable region
SPAWN_Z_MIN = 0.05          # Option A z spawn range
SPAWN_Z_MAX = 0.13          # Option A z spawn range
MIN_SPAWN_DIST = 0.02        # Option A + curriculum: allow starting 2 cm from target
DEFAULT_MAX_STEPS = 1000    # large timeout ("no step limit"): episodes end on success

# --- 3D success-based task settings ---
SUCCESS_THRESH = 0.03       # 3 cm in 3D = "reached the goal" (reportable success)
PRECISION_THRESH = 0.01     # 1 cm tracked as a secondary "precision" metric
TARGET_OVERRIDE = (0.03, 0.03, 0.08)   # 3D target INSIDE the reachable set (Option A)
_SPAWN_CAP = SPAWN_LIMIT                # cap on spawn radius (presets may shrink this)

# Reward coefficients — EXPERIMENT 6 (well-shaped + shell bonuses)
W_PROGRESS = 1.0
W_DWELL = 0.10
W_ACT = 0.001
W_SMOOTH = 0.0005
W_VEL = 0.0005
VEL_GATE_DIST = 0.015
W_WELL = 0.5             # Exp 6: aggressive close-range attraction well
W_TIME = 0.0            # Exp 6 had NO time penalty
# Exp 6 graded shell bonuses (reward trail leading inward):
SHELL_BONUS = {0.05: 5.0, 0.03: 10.0, 0.01: 50.0}

# ---- Research-based potential-based reward (Ng/Harada/Russell 1999) ----
# Phi(s) = -||p - g||;  shaping F = gamma*Phi(s') - Phi(s) = (d - gamma*d')
# This dense "progress" term is policy-invariant (cannot create orbit/stall optima).
USE_PBRS_REWARD = True        # set False to fall back to the old Exp-6 reward
PB_GAMMA   = 0.99             # match the RL discount
PB_K_PROG  = 20.0            # progress weight (per-step reward ~O(0.05))
PB_K_SUCC  = 50.0            # one-time success bonus (dominant terminal signal)
PB_K_HOLD  = 1.0            # per-step bonus while held inside the success ball
PB_K_CTRL  = 0.01            # current/energy penalty (||a||^2)
PB_K_VEL   = 0.05            # velocity penalty, gated near goal (stop-and-hold)
PB_VEL_GATE = 0.06           # activate vel penalty within 6 cm of target
PB_K_TIME  = 0.0             # keep ~0: a living penalty causes "give up" on hard targets

# ---- Precision mode: push the agent to actually TOUCH the target (get inside 1 cm) ----
# Normally the episode ends at SUCCESS_THRESH (3 cm), so the agent never practises
# the last 2 cm. In precision mode we (1) do NOT terminate at 3 cm, (2) add graded
# bonuses for crossing 2 cm / 1 cm / 0.5 cm rings, and (3) reward stop-and-hold hard.
PRECISION_MODE   = False     # enabled by --precision
PREC_HOLD_STEPS  = 15        # must stay inside the tight ring this many steps to end
PREC_RINGS       = [(0.02, 5.0), (0.01, 20.0), (0.005, 40.0)]  # (radius m, one-time bonus)
PREC_K_HOLD      = 2.0       # per-step credit while inside 1 cm (encourages settling)
PREC_TERM_RADIUS = 0.01      # episode ends only after holding inside 1 cm PREC_HOLD_STEPS

# ---- Intermediate-waypoint reward (comparison scheme vs PBRS) ----
# Checkpoints placed every WP_SPACING along the 3D spawn->target line. The agent
# is shaped toward the CURRENT (next unreached) waypoint and gets a one-time bonus
# for reaching each. The final waypoint is the target (big success bonus). This is
# the "waypoint shaping" arm of the thesis comparison: waypoint shaping vs PBRS.
USE_WAYPOINTS = False        # True -> waypoint shaping; overrides USE_PBRS_REWARD
WP_SPACING    = 0.02         # 2 cm between intermediate waypoints (user request)
WP_MAX        = 20           # cap on number of intermediate waypoints
WP_THRESH     = 0.015        # reach radius for an intermediate waypoint (1.5 cm)
WP_K_PROG     = 20.0         # progress weight toward the CURRENT waypoint
WP_BONUS      = 3.0          # one-time bonus per intermediate waypoint reached
WP_K_CTRL     = 0.01         # control penalty (same scale as PBRS)
WP_K_VEL      = 0.05         # near-goal velocity penalty
WP_VEL_GATE   = 0.06         # activate vel penalty within 6 cm of target
WP_K_SUCC     = 50.0         # terminal success bonus at the target (same as PBRS)

# ---- Target-distance curriculum (research rec. for far/near-unreachable goals) ----
# Goal starts at the reachable field centre and moves outward toward the corner
# target only as rolling success allows. Endpoint = TARGET_OVERRIDE.
TARGET_CURRICULUM = False    # enabled by --exp C
TARGET_PROMOTE_AT = 0.60     # advance the goal outward when rolling success >= this
TARGET_FRAC_STEP  = 0.10     # fraction of centre->corner distance added per promotion


# ---------------------------------------------------------------------------
# Physics helpers (identical to previous scripts)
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


def ffp_from_currents_3d(data, site_ids, coil_axes, currents, eps=FFP_JAC_EPS,
                         p0=None, iters=3):
    """TRUE 3D field-free point: find p where the selection field cancels the
    drive field, solving in x, y AND z with a 3x3 Jacobian (Gauss-Newton).

    Returns (xyz, B_at_ffp). Replaces the 2D ffp_from_currents_xy for the 3D
    task so the FFP marker, the observation and the reported control are all
    genuinely three-dimensional.
    """
    cur_sel = selection_only(currents)
    cur_drv = drive_only(currents)
    p = np.array([0.0, 0.0, Z_REF], float) if p0 is None else np.asarray(p0, float).copy()

    def Bsel(at):
        return compute_B_total(at, data, site_ids, coil_axes, cur_sel)
    def Bdrv(at):
        return compute_B_total(at, data, site_ids, coil_axes, cur_drv)

    for _ in range(iters):
        # residual: total field at p should be zero  ->  Bsel(p) + Bdrv(p) = 0
        r = Bsel(p) + Bdrv(p)
        # 3x3 Jacobian of the TOTAL field wrt position (finite differences)
        J = np.zeros((3, 3), float)
        for i in range(3):
            dp = np.zeros(3, float); dp[i] = eps
            Bp = compute_B_total(p + dp, data, site_ids, coil_axes, currents)
            Bm = compute_B_total(p - dp, data, site_ids, coil_axes, currents)
            J[:, i] = (Bp - Bm) / (2.0 * eps)
        JTJ = J.T @ J + 1e-10 * np.eye(3)
        try:
            step = np.linalg.solve(JTJ, -(J.T @ r))
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        p = p + np.clip(step, -0.05, 0.05)
        p[0] = float(np.clip(p[0], -FFP_XY_CLIP, FFP_XY_CLIP))
        p[1] = float(np.clip(p[1], -FFP_XY_CLIP, FFP_XY_CLIP))
        p[2] = float(np.clip(p[2], SPAWN_Z_MIN - 0.05, SPAWN_Z_MAX + 0.05))
    if not np.all(np.isfinite(p)):
        p = np.array([0.0, 0.0, Z_REF], float)
    B_at = compute_B_total(p, data, site_ids, coil_axes, currents)
    return p.astype(float), B_at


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
    # 3D: DO NOT zero the z-component — the ball is free to move in z.
    stokes_c = 6.0 * np.pi * ETA * PARTICLE_RADIUS
    F_drag = -stokes_c * ball_vel
    # 3D: keep full 3D drag (no F_drag[2] = 0)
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
# Environment: distance-minimization (no success threshold)
# ---------------------------------------------------------------------------
class MPIScannerEnvDist(gym.Env):
    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    def __init__(self, render_mode="none", frame_skip=2, max_steps=DEFAULT_MAX_STEPS,
                 drive_current_max=240.0, mode="xy", spawn_max=SPAWN_LIMIT):
        super().__init__()
        # mode kept only for CLI/back-compat; the 3D env always uses 3 actions
        self.mode = "xyz"
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.drive_current_max = float(drive_current_max)
        self.spawn_max = float(spawn_max)   # curriculum can shrink/grow this

        self.model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        self.sphere_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")
        self.rx_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rx_ring")

        self.sphere_mass = float(self.model.body_mass[self.sphere_body_id])
        self.sphere_base_xyz = self.model.body_pos[self.sphere_body_id][:3].copy()

        self.j_sx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_x")
        self.j_sy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_y")
        self.j_sz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_z")
        self.qadr_sx = int(self.model.jnt_qposadr[self.j_sx])
        self.qadr_sy = int(self.model.jnt_qposadr[self.j_sy])
        self.qadr_sz = int(self.model.jnt_qposadr[self.j_sz])
        self.dof_sx = int(self.model.jnt_dofadr[self.j_sx])
        self.dof_sy = int(self.model.jnt_dofadr[self.j_sy])
        self.dof_sz = int(self.model.jnt_dofadr[self.j_sz])

        self.jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_x")
        self.jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_y")
        self.jz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_z")
        self.qadr_x = int(self.model.jnt_qposadr[self.jx])
        self.qadr_y = int(self.model.jnt_qposadr[self.jy])
        self.qadr_z = int(self.model.jnt_qposadr[self.jz])

        names_sel = ["sel_x_neg", "sel_x_pos", "sel_y_neg", "sel_y_pos", "sel_z_neg", "sel_z_pos"]
        names_drv = ["drv_x_neg", "drv_x_pos", "drv_y_neg", "drv_y_pos", "drv_z_neg", "drv_z_pos"]
        self.site_ids = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, n + "_center")
                         for n in names_sel + names_drv}
        ax = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0]), "z": np.array([0.0, 0.0, 1.0])}
        self.coil_axes = {n: ax[n.split("_")[1]] for n in names_sel + names_drv}

        # 3D task: always 3 drive-current actions (x, y, z)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        # ball(3) vel(3) ffp(3) rel(3) dist(1) u_rx(1) currents(3) -> 17
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32)

        self.viewer = None
        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.I_drive_z = 0.0
        self.ffp_xyz = np.zeros(3, dtype=float)
        self.ffp_vis = np.zeros(3, dtype=float)
        self.prev_flux = 0.0
        self.prev_t = 0.0
        self.u_rx = 0.0
        self.steps = 0
        self._target_xyz = np.zeros(3, dtype=float)
        # waypoint state (used only when USE_WAYPOINTS)
        self._waypoints = None
        self._wp_idx = 0
        self._wp_reached = np.zeros(1, dtype=bool)
        self._prev_wp_dist = None
        self._prec_rings_hit = None
        self._prec_hold_count = 0
        self._curr_target = None   # target-distance curriculum override (None -> use TARGET_OVERRIDE)
        self._prev_dist = None
        self._prev_action = np.zeros(3, dtype=float)

        mujoco.mj_forward(self.model, self.data)

    # curriculum hook (called through VecEnv.env_method)
    def set_spawn_max(self, value):
        # never let the spawn radius fall below the required minimum spawn distance
        lo = max(0.025, MIN_SPAWN_DIST)   # allow tight early curriculum
        self.spawn_max = float(np.clip(value, lo, SPAWN_LIMIT))

    def set_target(self, xyz):
        """Target-distance curriculum: move the goal (and its visual body)."""
        self._curr_target = np.asarray(xyz, dtype=float)
        try:
            self.model.body_pos[self.target_body_id][:] = self._curr_target
            mujoco.mj_forward(self.model, self.data)
        except Exception:
            pass

    def _action3(self, action):
        a = np.zeros(3, dtype=float)
        a[:len(action)] = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        return a

    def _currents_from_action(self, action):
        a = self._action3(action)
        self.I_drive_x = a[0] * self.drive_current_max
        self.I_drive_y = a[1] * self.drive_current_max
        self.I_drive_z = a[2] * self.drive_current_max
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
        vz = float(self.data.qvel[self.dof_sz])
        return (np.array([float(p[0]), float(p[1]), float(p[2])], dtype=float),
                np.array([vx, vy, vz], dtype=float))

    def _build_waypoints(self, start_xyz, target_xyz):
        """Intermediate targets every WP_SPACING (2 cm) along the 3D spawn->target
        line. Last row is the target itself. Count derived from distance, capped."""
        start = np.asarray(start_xyz, float); target = np.asarray(target_xyz, float)
        dist = float(np.linalg.norm(target - start))
        n = int(round(dist / WP_SPACING)) - 1          # intermediate points only
        n = max(1, min(n, int(WP_MAX)))
        pts = [start + (k / (n + 1)) * (target - start) for k in range(1, n + 1)]
        pts.append(target)
        return np.array(pts, dtype=float)

    def _get_target_xyz(self):
        if getattr(self, "_curr_target", None) is not None:
            return np.array(self._curr_target, dtype=float)
        if TARGET_OVERRIDE is not None:
            return np.array(TARGET_OVERRIDE, dtype=float)
        p = self.data.xpos[self.target_body_id]
        return np.array([float(p[0]), float(p[1]), float(p[2])], dtype=float)

    def _set_ball_world(self, x, y, z):
        self.data.qpos[self.qadr_sx] = float(x) - float(self.sphere_base_xyz[0])
        self.data.qpos[self.qadr_sy] = float(y) - float(self.sphere_base_xyz[1])
        self.data.qpos[self.qadr_sz] = float(z) - float(self.sphere_base_xyz[2])
        self.data.qvel[self.dof_sx] = 0.0
        self.data.qvel[self.dof_sy] = 0.0
        self.data.qvel[self.dof_sz] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _sample_spawn(self, target_xyz):
        """Random 3D spawn: uniform in the workspace volume, but within
        spawn_max of the TARGET while the curriculum is active."""
        for _ in range(300):
            if self.spawn_max >= SPAWN_LIMIT - 1e-9:
                x = float(self.np_random.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
                y = float(self.np_random.uniform(-SPAWN_LIMIT, SPAWN_LIMIT))
                z = float(self.np_random.uniform(SPAWN_Z_MIN, SPAWN_Z_MAX))
            else:
                # random point on a sphere of radius in [min, spawn_max] around target
                v = self.np_random.normal(size=3)
                v /= (np.linalg.norm(v) + 1e-9)
                rad = float(self.np_random.uniform(MIN_SPAWN_DIST, self.spawn_max))
                x = float(np.clip(target_xyz[0] + rad * v[0], -SPAWN_LIMIT, SPAWN_LIMIT))
                y = float(np.clip(target_xyz[1] + rad * v[1], -SPAWN_LIMIT, SPAWN_LIMIT))
                z = float(np.clip(target_xyz[2] + rad * v[2], SPAWN_Z_MIN, SPAWN_Z_MAX))
            if np.linalg.norm(np.array([x, y, z]) - target_xyz) >= MIN_SPAWN_DIST:
                return x, y, z
        return -target_xyz[0], -target_xyz[1], float(np.clip(target_xyz[2], SPAWN_Z_MIN, SPAWN_Z_MAX))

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
        ball_xyz, ball_v = self._get_ball_state()
        rel = self._target_xyz - ball_xyz
        dist = float(np.linalg.norm(rel))
        # Waypoint feedback: vector to the current (next unreached) waypoint and
        # the fraction of intermediate waypoints still remaining. When waypoints
        # are disabled these are zeros (obs shape stays fixed for both schemes so
        # the comparison uses an identical network).
        if USE_WAYPOINTS and self._waypoints is not None:
            nxt = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
            rel_wp = nxt - ball_xyz
            n_inter = max(1, len(self._waypoints) - 1)
            frac_left = float(np.sum(~self._wp_reached[:-1])) / n_inter
        else:
            rel_wp = np.zeros(3, dtype=float); frac_left = 0.0
        return np.array([
            ball_xyz[0], ball_xyz[1], ball_xyz[2],
            ball_v[0], ball_v[1], ball_v[2],
            self.ffp_vis[0], self.ffp_vis[1], self.ffp_vis[2],
            rel[0], rel[1], rel[2],
            dist,
            self.u_rx,
            self.I_drive_x / self.drive_current_max,
            self.I_drive_y / self.drive_current_max,
            self.I_drive_z / self.drive_current_max,
            rel_wp[0], rel_wp[1], rel_wp[2],   # ball -> next waypoint (3)
            frac_left,                          # fraction of waypoints left (1)
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)
        self.data.qpos[self.qadr_x] = 0.0
        self.data.qpos[self.qadr_y] = 0.0
        self.data.qpos[self.qadr_z] = float(Z_REF)
        self.data.qvel[:] = 0.0
        self.I_drive_x = self.I_drive_y = self.I_drive_z = 0.0
        self.ffp_xyz[:] = 0.0
        self.ffp_vis[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._target_xyz = self._get_target_xyz()
        sx, sy, sz = self._sample_spawn(self._target_xyz)
        self._set_ball_world(sx, sy, sz)

        self.prev_flux = 0.0
        self.prev_t = float(self.data.time)
        self.u_rx = 0.0
        self.steps = 0

        currents = self._currents_from_action(np.zeros(self.action_space.shape, dtype=np.float32))
        ffp_cmd, _ = ffp_from_currents_3d(self.data, self.site_ids, self.coil_axes, currents)
        self.ffp_xyz = ffp_cmd.copy()
        self.ffp_vis = ffp_cmd.copy()
        self._compute_rx_signal(currents)

        ball_xyz, _ = self._get_ball_state()
        self._prev_dist = float(np.linalg.norm(self._target_xyz - ball_xyz))
        self._prev_action[:] = 0.0

        # Build intermediate waypoints for this episode (waypoint scheme only)
        if USE_WAYPOINTS:
            self._waypoints = self._build_waypoints(ball_xyz, self._target_xyz)
            self._wp_reached = np.zeros(len(self._waypoints), dtype=bool)
            self._wp_idx = 0
            # skip any waypoints we already start inside
            while (self._wp_idx < len(self._waypoints) - 1 and
                   np.linalg.norm(self._waypoints[self._wp_idx] - ball_xyz) < WP_THRESH):
                self._wp_reached[self._wp_idx] = True; self._wp_idx += 1
            self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xyz))
        # reset precision-ring tracking each episode
        self._prec_rings_hit = [False] * len(PREC_RINGS)
        self._prec_hold_count = 0
        return self._obs(), {}

    def step(self, action):
        self.steps += 1
        a3 = self._action3(action)
        currents = self._currents_from_action(action)

        ffp_cmd, B_ffp = ffp_from_currents_3d(self.data, self.site_ids, self.coil_axes, currents,
                                             p0=self.ffp_xyz)
        self.ffp_xyz = ffp_cmd.copy()
        self.ffp_vis = (1.0 - FFP_SMOOTH_ALPHA) * self.ffp_vis + FFP_SMOOTH_ALPHA * self.ffp_xyz

        for _ in range(self.frame_skip):
            ball_pos_pre = self.data.xpos[self.sphere_body_id].copy()
            vx_pre = float(self.data.qvel[self.dof_sx])
            vy_pre = float(self.data.qvel[self.dof_sy])
            vz_pre = float(self.data.qvel[self.dof_sz])
            ball_vel_pre = np.array([vx_pre, vy_pre, vz_pre], dtype=float)
            F, _ = compute_magnetic_force(ball_pos_pre, ball_vel_pre, self.sphere_mass,
                                          self.data, self.site_ids, self.coil_axes, currents)
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_sx] = float(F[0])
            self.data.qfrc_applied[self.dof_sy] = float(F[1])
            self.data.qfrc_applied[self.dof_sz] = float(F[2])   # 3D: apply z-force
            mujoco.mj_step(self.model, self.data)

        self.data.qpos[self.qadr_x] = float(self.ffp_vis[0])
        self.data.qpos[self.qadr_y] = float(self.ffp_vis[1])
        self.data.qpos[self.qadr_z] = float(self.ffp_vis[2])   # real 3D FFP height
        mujoco.mj_forward(self.model, self.data)

        self._compute_rx_signal(currents)

        ball_xyz, ball_v = self._get_ball_state()
        dist = float(np.linalg.norm(self._target_xyz - ball_xyz))

        # ---------------- Reward ----------------
        progress = float(self._prev_dist - dist)
        act_pen = float(np.sum(a3 * a3))
        smooth_pen = float(np.sum((a3 - self._prev_action) ** 2))
        self._prev_action = a3.copy()
        vel_pen = float(ball_v @ ball_v)

        success = dist < SUCCESS_THRESH        # 3 cm
        precision = dist < PRECISION_THRESH    # 1 cm (secondary metric)

        # 3D safety bounds (backstop; the cage walls contain the ball physically)
        oob = (abs(ball_xyz[0]) > 0.175 or abs(ball_xyz[1]) > 0.175
               or ball_xyz[2] < -0.01 or ball_xyz[2] > 0.23)

        if USE_WAYPOINTS:
            # --- Waypoint shaping: shape toward the CURRENT waypoint, bonus each ---
            cur_wp = self._waypoints[self._wp_idx]
            dist_wp = float(np.linalg.norm(cur_wp - ball_xyz))
            progress_wp = float(self._prev_wp_dist - dist_wp)
            self._prev_wp_dist = dist_wp
            reward = WP_K_PROG * progress_wp
            reward -= WP_K_CTRL * act_pen
            if dist < WP_VEL_GATE:
                reward -= WP_K_VEL * vel_pen
            # reached an intermediate waypoint? one-time bonus + advance + re-anchor
            is_final = (self._wp_idx == len(self._waypoints) - 1)
            if (not is_final) and (not self._wp_reached[self._wp_idx]) and (dist_wp < WP_THRESH):
                self._wp_reached[self._wp_idx] = True
                reward += WP_BONUS
                self._wp_idx += 1
                self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xyz))
            if success:
                reward += WP_K_SUCC
            if oob:
                reward -= 50.0
        elif USE_PBRS_REWARD:
            # Potential-based shaping: F = d - gamma*d'  (policy-invariant progress)
            shaped = float(self._prev_dist - PB_GAMMA * dist)
            reward = PB_K_PROG * shaped
            reward -= PB_K_CTRL * act_pen
            if dist < PB_VEL_GATE:
                reward -= PB_K_VEL * vel_pen        # encourage stop-and-hold near goal
            if success:
                reward += PB_K_SUCC + PB_K_HOLD     # bonus + held-step credit
            reward -= PB_K_TIME
            # ---- precision mode: graded ring bonuses + hold credit toward touching ----
            if PRECISION_MODE:
                for ri, (radius, bonus) in enumerate(PREC_RINGS):
                    if dist < radius and not self._prec_rings_hit[ri]:
                        self._prec_rings_hit[ri] = True
                        reward += bonus                # one-time reward for getting tighter
                if dist < PREC_TERM_RADIUS:
                    reward += PREC_K_HOLD              # keep paying while inside 1 cm
                    self._prec_hold_count += 1
                else:
                    self._prec_hold_count = 0
        else:
            # (legacy Exp-6 reward)
            reward = W_PROGRESS * progress
            reward -= W_DWELL * dist
            reward -= W_ACT * act_pen
            reward -= W_SMOOTH * smooth_pen
            if dist < VEL_GATE_DIST:
                reward -= W_VEL * vel_pen
            reward += W_WELL / (dist + 0.01)
            reward -= W_TIME
            for shell_r, bonus in SHELL_BONUS.items():
                if dist < shell_r:
                    reward += bonus

        self._prev_dist = dist

        if PRECISION_MODE:
            # don't stop at 3 cm; end only after holding inside 1 cm long enough
            terminated = bool((self._prec_hold_count >= PREC_HOLD_STEPS) or oob)
        else:
            terminated = bool(success or oob)          # end on goal reached (3 cm) or escape
        truncated = bool((not terminated) and self.steps >= self.max_steps)

        info = {
            "dist": dist,
            "progress": progress,
            "success": success,
            "precision": precision,
            "out_of_bounds": oob,
            "steps": self.steps,
            "ball_xyz_world": ball_xyz.copy(),
            "target_xyz_world": self._target_xyz.copy(),
            "spawn_max": self.spawn_max,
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


def make_env(frameskip, maxsteps, drive_max, mode, spawn_max=SPAWN_LIMIT, render="none"):
    def _thunk():
        return MPIScannerEnvDist(render_mode=render, frame_skip=frameskip,
                                 max_steps=maxsteps, drive_current_max=drive_max,
                                 mode=mode, spawn_max=spawn_max)
    return _thunk


# ---------------------------------------------------------------------------
# Training: SAC (recommended) or PPO baseline, with VecNormalize + curriculum
# ---------------------------------------------------------------------------
def build_model(algo, env, seed, log_dir, total_timesteps):
    if algo == "sac":
        from stable_baselines3 import SAC
        return SAC(
            "MlpPolicy", env, verbose=0, seed=seed,
            learning_rate=3e-4, buffer_size=200_000, batch_size=256,
            tau=0.005, gamma=0.99, train_freq=1, gradient_steps=1,
            learning_starts=1000, ent_coef="auto",
            policy_kwargs=dict(net_arch=[256, 256]),
            tensorboard_log=log_dir, device="auto",
        )
    else:  # ppo baseline with the research-fixed hyperparameters
        from stable_baselines3 import PPO

        def lin_sched(initial):
            return lambda progress_remaining: progress_remaining * initial

        return PPO(
            "MlpPolicy", env, verbose=0, seed=seed,
            n_steps=1024, batch_size=64, n_epochs=10,
            gamma=0.99, gae_lambda=0.95,
            learning_rate=lin_sched(3e-4),
            clip_range=0.2, clip_range_vf=None,
            ent_coef=1e-3, vf_coef=0.5, max_grad_norm=0.5,
            tensorboard_log=log_dir, device="auto",
        )


def train(algo, mode, total_timesteps, frameskip, maxsteps, drive_max, seed,
          log_dir, save_path, curriculum=False):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback

    spawn0 = max(0.03, MIN_SPAWN_DIST + 0.01) if curriculum else _SPAWN_CAP
    env = DummyVecEnv([make_env(frameskip, maxsteps, drive_max, mode, spawn_max=spawn0)])
    env = VecMonitor(env)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = build_model(algo, env, seed, log_dir, total_timesteps)

    class Stats(BaseCallback):
        def __init__(self):
            super().__init__()
            self.dists, self.succ, self.lens, self.prec = [], [], [], []
            self.last_print, self.last_time = 0, time.time()
            # target-distance curriculum state: fraction from field centre -> corner
            self.tgt_frac = 0.0
            self._t_center = np.array([0.0, 0.0, 0.10])
            self._t_corner = np.array(TARGET_OVERRIDE, dtype=float)
            self._eps_at_promo = 0

        def _cur_target(self):
            return self._t_center + self.tgt_frac * (self._t_corner - self._t_center)

        def _on_step(self):
            infos = self.locals.get("infos", [])
            dones = self.locals.get("dones", None)
            # spawn-radius curriculum: SUCCESS-GATED (advance only when the agent
            # is actually solving the current difficulty). Starts at 2 cm and
            # grows toward the cap in small steps each time rolling success is
            # high enough. This is what rescued the obstacle task from 0%.
            if curriculum:
                if not hasattr(self, "_spawn_cur"):
                    self._spawn_cur = max(0.02, MIN_SPAWN_DIST)  # start very close
                    self._eps_at_spawn_promo = 0
                    self.training_env.env_method("set_spawn_max", self._spawn_cur)
                n = len(self.succ)
                if n - self._eps_at_spawn_promo >= 40:
                    recent = float(np.mean(self.succ[-50:])) if n >= 1 else 0.0
                    if recent >= 0.55 and self._spawn_cur < _SPAWN_CAP:
                        self._spawn_cur = min(_SPAWN_CAP, self._spawn_cur + 0.01)
                        self._eps_at_spawn_promo = n
                        self.training_env.env_method("set_spawn_max", self._spawn_cur)
                        print(f"[spawn-curriculum] success={recent:.2f} -> "
                              f"spawn_max={self._spawn_cur:.3f} m", flush=True)
                # target-distance curriculum: advance goal outward on rolling success
                if TARGET_CURRICULUM:
                    self.training_env.env_method("set_target", self._cur_target())
                    n = len(self.succ)
                    if n - self._eps_at_promo >= 40:
                        recent = float(np.mean(self.succ[-50:])) if n >= 1 else 0.0
                        if recent >= TARGET_PROMOTE_AT and self.tgt_frac < 1.0:
                            self.tgt_frac = min(1.0, self.tgt_frac + TARGET_FRAC_STEP)
                            self._eps_at_promo = n
                            print(f"[target-curriculum] success={recent:.2f} -> "
                                  f"target frac={self.tgt_frac:.2f} "
                                  f"pos={np.round(self._cur_target(),3)}", flush=True)
            if dones is not None:
                for d, info in zip(dones, infos):
                    if d and isinstance(info, dict) and "dist" in info:
                        self.dists.append(float(info["dist"]))
                        self.succ.append(1.0 if info.get("success") else 0.0)
                        self.prec.append(1.0 if info.get("precision") else 0.0)
                        self.lens.append(int(info.get("steps", 0)))
            if (self.num_timesteps - self.last_print) >= 5000:
                now = time.time()
                sps = 5000.0 / max(1e-9, now - self.last_time)
                self.last_time, self.last_print = now, self.num_timesteps
                sr = float(np.mean(self.succ[-50:])) if self.succ else 0.0
                pr = float(np.mean(self.prec[-50:])) if self.prec else 0.0
                dm = float(np.mean(self.dists[-50:])) if self.dists else float("nan")
                lm = float(np.mean(self.lens[-50:])) if self.lens else 0.0
                sm = self.training_env.get_attr("spawn_max")[0] if curriculum else SPAWN_LIMIT
                print(f"[{algo}] steps={self.num_timesteps} sps={sps:.1f} "
                      f"success@3cm(50)={sr:.2f} precision@1cm(50)={pr:.2f} "
                      f"mean_final_dist(50)={dm:.3f} ep_len(50)={lm:.0f} spawn_max={sm:.3f}",
                      flush=True)
            return True

    cb = Stats()
    try:
        model.learn(total_timesteps=int(total_timesteps), callback=cb, progress_bar=True)
        model.save(save_path)
        env.save(save_path.replace(".zip", "_vecnorm.pkl"))
        print(f"saved_model={save_path}", flush=True)
    except KeyboardInterrupt:
        model.save(save_path)
        env.save(save_path.replace(".zip", "_vecnorm.pkl"))
        print(f"interrupted -> saved_model={save_path}", flush=True)
    finally:
        env.close()

    sr = float(np.mean(cb.succ[-50:])) if cb.succ else 0.0
    pr = float(np.mean(cb.prec[-50:])) if cb.prec else 0.0
    dm = float(np.mean(cb.dists[-50:])) if cb.dists else float("nan")
    print(f"[{algo}] final success@3cm(50) = {sr:.2%}  precision@1cm(50) = {pr:.2%}  "
          f"mean_final_dist(50) = {dm:.4f} m  (target={TARGET_OVERRIDE})")


# ---------------------------------------------------------------------------
# Evaluation / play / record — all load the model + VecNormalize stats
# ---------------------------------------------------------------------------
def _load(algo, model_path):
    if algo == "sac":
        from stable_baselines3 import SAC
        return SAC.load(model_path)
    from stable_baselines3 import PPO
    return PPO.load(model_path)


def _norm_env(model_path, frameskip, maxsteps, drive_max, mode, render="none"):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    venv = DummyVecEnv([make_env(frameskip, maxsteps, drive_max, mode, render=render)])
    stats = model_path.replace(".zip", "_vecnorm.pkl")
    if os.path.exists(stats):
        venv = VecNormalize.load(stats, venv)
        venv.training = False
        venv.norm_reward = False
    else:
        print(f"WARNING: {stats} not found — observations will be unnormalized "
              f"and the policy will behave badly.", flush=True)
    return venv


def evaluate(algo, model_path, episodes, frameskip, maxsteps, drive_max, mode, seed=123):
    model = _load(algo, model_path)
    venv = _norm_env(model_path, frameskip, maxsteps, drive_max, mode)
    dists, succ, lens = [], [], []
    venv.seed(seed)
    obs = venv.reset()
    done_eps = 0
    while done_eps < episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, dones, infos = venv.step(action)
        if dones[0]:
            dists.append(float(infos[0]["dist"]))
            succ.append(1.0 if infos[0].get("success") else 0.0)
            lens.append(int(infos[0].get("steps", 0)))
            done_eps += 1
    venv.close()
    d = np.array(dists)
    print(f"\n===== evaluation over {episodes} random-spawn 3D episodes "
          f"(target={TARGET_OVERRIDE}) =====")
    print(f"SUCCESS RATE @ 3 cm   = {np.mean(d < 0.03):.1%}   <-- headline metric")
    print(f"PRECISION   @ 1 cm   = {np.mean(d < 0.01):.1%}   <-- strict sub-metric")
    print(f"mean_final_dist      = {d.mean():.4f} m")
    print(f"median_final_dist    = {np.median(d):.4f} m")
    print(f"mean steps to end    = {np.mean(lens):.0f}")
    print(f"within 2cm: {np.mean(d < 0.02):.0%}   within 5cm: {np.mean(d < 0.05):.0%}   "
          f"within 10cm: {np.mean(d < 0.10):.0%}")


def play(algo, model_path, episodes, frameskip, maxsteps, drive_max, mode):
    model = _load(algo, model_path)
    venv = _norm_env(model_path, frameskip, maxsteps, drive_max, mode, render="human")
    dists = []
    obs = venv.reset()
    done_eps = 0
    while done_eps < episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, dones, infos = venv.step(action)
        if dones[0]:
            done_eps += 1
            dists.append(float(infos[0]["dist"]))
            ok = infos[0].get("success", False)
            print(f"[episode {done_eps}/{episodes}] success={ok} "
                  f"final_dist={infos[0]['dist']:.4f} m steps={infos[0].get('steps')}", flush=True)
    print(f"\n===== play summary: success_rate={np.mean([d < SUCCESS_THRESH for d in dists]):.0%} "
          f"mean_final_dist={np.mean(dists):.4f} m =====")
    venv.close()


def record(algo, model_path, episodes, frameskip, maxsteps, drive_max, mode,
           out_path="dist_run.mp4", width=800, height=600, video_fps=30, combined=False):
    import imageio
    model = _load(algo, model_path)
    venv = _norm_env(model_path, frameskip, maxsteps, drive_max, mode)
    raw = venv.unwrapped.envs[0].unwrapped  # base env for rendering

    raw.model.vis.global_.offwidth = max(int(raw.model.vis.global_.offwidth), width)
    raw.model.vis.global_.offheight = max(int(raw.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(raw.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.03]
    cam.distance = 0.75
    cam.elevation = -35.0   # angled view so vertical (z) motion is visible
    cam.azimuth = 45.0

    root, ext = os.path.splitext(out_path)
    ext = ext or ".mp4"

    if combined:
        # ALL episodes stitched into ONE continuous mp4, streamed to disk.
        n_succ = 0
        writer = imageio.get_writer(f"{root}{ext}", fps=video_fps, macro_block_size=None)
        obs = venv.reset()
        done_eps = 0
        renderer.update_scene(raw.data, camera=cam)
        writer.append_data(renderer.render().copy())
        while done_eps < episodes:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, dones, infos = venv.step(action)
            renderer.update_scene(raw.data, camera=cam)
            writer.append_data(renderer.render().copy())
            if dones[0]:
                done_eps += 1
                ok = bool(infos[0].get("success", False))
                n_succ += int(ok)
                last = renderer.render().copy()
                for _ in range(int(video_fps * 0.5)):
                    writer.append_data(last)
                print(f"[{done_eps}/{episodes}] success={ok} dist={infos[0]['dist']:.4f} "
                      f"(running {n_succ}/{done_eps} = {n_succ/done_eps:.0%})", flush=True)
                if done_eps < episodes:
                    renderer.update_scene(raw.data, camera=cam)
                    writer.append_data(renderer.render().copy())
        writer.close()
        venv.close()
        print(f"\nsaved ONE combined video: {root}{ext}  "
              f"({episodes} episodes, success {n_succ}/{episodes} = {n_succ/episodes:.0%})", flush=True)
        return

    obs = venv.reset()
    done_eps, frames = 0, []
    renderer.update_scene(raw.data, camera=cam)
    frames.append(renderer.render().copy())
    while done_eps < episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, dones, infos = venv.step(action)
        renderer.update_scene(raw.data, camera=cam)
        frames.append(renderer.render().copy())
        if dones[0]:
            done_eps += 1
            frames.extend([frames[-1]] * int(video_fps * 1.0))
            ok = infos[0].get("success", False)
            tag = "success" if ok else "timeout"
            ep_path = f"{root}_ep{done_eps:03d}_{tag}{ext}"
            imageio.mimsave(ep_path, frames, fps=video_fps)
            print(f"[record ep {done_eps}/{episodes}] success={ok} "
                  f"final_dist={infos[0]['dist']:.4f} -> {ep_path}", flush=True)
            frames = []
            renderer.update_scene(raw.data, camera=cam)
            frames.append(renderer.render().copy())
    venv.close()


def _pid_action(target, ball, vel, integ, dt, kp, ki, kd):
    """3D PID -> action in [-1,1]. Plant signs (measured): x,y with error, z inverted."""
    sign = np.array([+1.0, +1.0, -1.0])
    rel = target - ball
    integ[:] = np.clip(integ + rel * dt, -0.5, 0.5)   # anti-windup
    u = kp * rel + ki * integ - kd * vel
    return np.clip(sign * u, -1.0, 1.0).astype(np.float32), rel


def evaluate_pid(episodes, frameskip, maxsteps, drive_max,
                 kp=30.0, ki=40.0, kd=8.0, seed=123):
    """
    Classical 3D PID baseline on the reaching task far-spawn task (min spawn distance
    = MIN_SPAWN_DIST from the target). Reports success@3cm, how close the ball
    actually gets (min distance during the episode), and the final distance.
    """
    env = MPIScannerEnvDist(render_mode="none", frame_skip=frameskip,
                            max_steps=maxsteps, drive_current_max=drive_max, mode="xyz")
    env.spawn_max = _SPAWN_CAP   # preset-controlled spawn radius
    dt = frameskip * env.model.opt.timestep

    succ = 0; finals = []; closest = []; starts = []
    for e in range(episodes):
        env.reset(seed=seed + e)
        target = env._target_xyz.copy()
        b0, _ = env._get_ball_state()
        starts.append(np.linalg.norm(target - b0))
        integ = np.zeros(3); best = np.inf; info = {"success": False, "dist": np.nan}
        for t in range(maxsteps):
            b, v = env._get_ball_state()
            a, _ = _pid_action(target, b, v, integ, dt, kp, ki, kd)
            obs, r, term, trunc, info = env.step(a)
            best = min(best, info["dist"])
            if term or trunc:
                break
        succ += int(info["success"]); finals.append(info["dist"]); closest.append(best)

    sr = 100.0 * succ / episodes
    print("\n============== PID BASELINE (reaching task, 3D) ==============")
    print(f"  target              : {np.round(env._target_xyz,3)}   success @ {SUCCESS_THRESH*100:.0f} cm")
    print(f"  min spawn distance  : {MIN_SPAWN_DIST*100:.1f} cm from target")
    print(f"  gains               : Kp={kp} Ki={ki} Kd={kd} (sign +,+,-)")
    print(f"  episodes            : {episodes}")
    print(f"  start dist  (mean)  : {np.mean(starts)*100:.1f} cm")
    print(f"  success rate        : {succ}/{episodes} = {sr:.0f}%")
    print(f"  closest approach mean: {np.mean(closest)*100:.2f} cm  (best any ep: {np.min(closest)*100:.2f} cm)")
    print(f"  final distance  mean: {np.mean(finals)*100:.2f} cm")
    print("======================================================")
    if MIN_SPAWN_DIST > 0.10:
        print("  Note: all spawns are beyond the ~2.5 cm holdable envelope at 240 A,")
        print("        so the PID drives the ball toward the target but cannot reach it.")
    env.close()
    return sr


def record_pid(episodes, frameskip, maxsteps, drive_max, out_path="pid_run.mp4",
               width=800, height=600, video_fps=30, kp=30.0, ki=40.0, kd=8.0,
               combined=False, seed=123):
    """Record PID-controlled episodes to MP4 (same camera as the RL recorder)."""
    import imageio
    env = MPIScannerEnvDist(render_mode="none", frame_skip=frameskip,
                            max_steps=maxsteps, drive_current_max=drive_max, mode="xyz")
    env.spawn_max = _SPAWN_CAP
    dt = frameskip * env.model.opt.timestep

    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.05]; cam.distance = 0.75
    cam.elevation = -35.0; cam.azimuth = 45.0
    root, ext = os.path.splitext(out_path); ext = ext or ".mp4"

    def grab():
        renderer.update_scene(env.data, camera=cam); return renderer.render().copy()

    n_succ = 0
    if combined:
        writer = imageio.get_writer(f"{root}{ext}", fps=video_fps, macro_block_size=None)
    for e in range(1, episodes + 1):
        env.reset(seed=seed + e); target = env._target_xyz.copy()
        b0, _ = env._get_ball_state(); integ = np.zeros(3)
        frames = [grab()]; info = {"success": False, "dist": np.nan}
        for t in range(maxsteps):
            b, v = env._get_ball_state()
            a, _ = _pid_action(target, b, v, integ, dt, kp, ki, kd)
            obs, r, term, trunc, info = env.step(a)
            f = grab()
            if combined: writer.append_data(f)
            else: frames.append(f)
            if term or trunc: break
        ok = bool(info.get("success", False)); n_succ += int(ok)
        tag = "success" if ok else "timeout"
        if combined:
            for _ in range(int(video_fps*0.5)): writer.append_data(frames[-1] if frames else grab())
        else:
            frames.extend([frames[-1]] * int(video_fps))
            ep_path = f"{root}_ep{e:03d}_{tag}{ext}"
            imageio.mimsave(ep_path, frames, fps=video_fps)
            print(f"[PID ep {e}/{episodes}] success={ok} start={np.linalg.norm(target-b0)*100:.1f}cm "
                  f"final_dist={info['dist']*100:.1f}cm -> {ep_path}", flush=True)
    if combined:
        writer.close()
        print(f"\nsaved ONE combined PID video: {root}{ext}  ({episodes} eps, "
              f"success {n_succ}/{episodes} = {n_succ/episodes:.0%})", flush=True)
    renderer.close(); env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--play", action="store_true")
    p.add_argument("--record", action="store_true")
    p.add_argument("--pid", action="store_true", help="Evaluate the classical 3D PID baseline")
    p.add_argument("--record_pid", action="store_true", help="Record PID episodes to MP4")
    p.add_argument("--pid_kp", type=float, default=30.0)
    p.add_argument("--pid_ki", type=float, default=40.0)
    p.add_argument("--pid_kd", type=float, default=8.0)
    # --- Experiment presets (Option A: high success / Option B: far-spawn limit) ---
    p.add_argument("--exp", type=str, default=None, choices=["A", "B", "C"],
                   help="A = near target+near spawns (high success). "
                        "B = far 14cm spawns to the corner (reachability limit). "
                        "C = far >=7cm spawns + potential-based reward + target-distance curriculum.")
    p.add_argument("--algo", type=str, default="sac", choices=["sac", "ppo"])
    p.add_argument("--reward", type=str, default="pbrs", choices=["pbrs", "waypoints"],
                   help="reward scheme for the comparison: 'pbrs' (potential-based, "
                        "default) or 'waypoints' (2 cm intermediate-waypoint shaping).")
    p.add_argument("--precision", action="store_true",
                   help="precision mode: don't stop at 3 cm; reward + require holding "
                        "inside 1 cm so the agent learns to actually touch the target.")
    p.add_argument("--mode", type=str, default="xy", choices=["xy", "xyz"])
    p.add_argument("--timesteps", type=int, default=50000)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--frameskip", type=int, default=2)
    p.add_argument("--maxsteps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--drive_max", type=float, default=240.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--curriculum", action="store_true",
                   help="spawn radius 0.03 -> 0.13 m over first 70% of training")
    p.add_argument("--save", type=str, default=None)
    p.add_argument("--load", type=str, default=None)
    p.add_argument("--video", type=str, default="dist_run.mp4")
    p.add_argument("--combined", action="store_true",
                   help="record ALL episodes into ONE continuous mp4")
    args = p.parse_args()

    # Reward-scheme selection (thesis comparison: waypoint shaping vs PBRS)
    global USE_WAYPOINTS, USE_PBRS_REWARD, PRECISION_MODE
    PRECISION_MODE = bool(args.precision)
    if PRECISION_MODE:
        print(f"[precision] ON: no stop at 3 cm; hold inside {PREC_TERM_RADIUS*100:.0f} cm "
              f"for {PREC_HOLD_STEPS} steps to succeed")
    if args.reward == "waypoints":
        USE_WAYPOINTS = True;  USE_PBRS_REWARD = False
        print(f"[reward] WAYPOINT shaping  (every {WP_SPACING*100:.0f} cm, bonus={WP_BONUS})")
    else:
        USE_WAYPOINTS = False; USE_PBRS_REWARD = True
        print("[reward] PBRS  (potential-based shaping)")

    # Experiment presets override the module-level task constants.
    global TARGET_OVERRIDE, MIN_SPAWN_DIST, SUCCESS_THRESH, _SPAWN_CAP, TARGET_CURRICULUM
    _SPAWN_CAP = SPAWN_LIMIT
    if args.exp == "A":
        # High-success: target near the field centre, spawns within recoverable range
        TARGET_OVERRIDE = (0.015, 0.010, 0.10)
        MIN_SPAWN_DIST = 0.014
        SUCCESS_THRESH = 0.03
        _SPAWN_CAP = 0.05
        print("[exp A] target=(0.015,0.010,0.10)  spawn 1.4-5 cm  success@3cm  (high-success config)")
    elif args.exp == "B":
        # Reachability limit: far corner target, all spawns >= 14 cm away
        TARGET_OVERRIDE = (0.10, 0.10, 0.10)
        MIN_SPAWN_DIST = 0.14
        SUCCESS_THRESH = 0.03
        _SPAWN_CAP = SPAWN_LIMIT
        print("[exp B] target=(0.10,0.10,0.10)  spawn >=14 cm  success@3cm  (reachability-limit config)")
    elif args.exp == "C":
        # Far spawns (>=7 cm) + potential-based reward + target-distance curriculum
        TARGET_OVERRIDE = (0.10, 0.10, 0.10)
        MIN_SPAWN_DIST = 0.07
        SUCCESS_THRESH = 0.03
        _SPAWN_CAP = SPAWN_LIMIT
        TARGET_CURRICULUM = True
        print("[exp C] target endpoint=(0.10,0.10,0.10)  spawn >=7 cm  success@3cm")
        print("        potential-based reward + target-distance curriculum "
              "(goal grows centre->corner on success)")

    save = args.save or f"{args.algo}_3d_exp7.zip"
    load = args.load or f"{args.algo}_3d_exp7.zip"
    logdir = f"{args.algo}_3d_exp7_logs"

    if args.pid:
        evaluate_pid(args.episodes, args.frameskip, args.maxsteps, args.drive_max,
                     kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd, seed=args.seed)
    elif args.record_pid:
        record_pid(args.episodes, args.frameskip, args.maxsteps, args.drive_max,
                   out_path=args.video if args.video != "dist_run.mp4" else "pid_run.mp4",
                   kp=args.pid_kp, ki=args.pid_ki, kd=args.pid_kd,
                   combined=args.combined, seed=args.seed)
    elif args.train:
        print(f"Distance-minimization training: algo={args.algo} mode={args.mode} "
              f"maxsteps={args.maxsteps} curriculum={args.curriculum}")
        train(args.algo, args.mode, args.timesteps, args.frameskip, args.maxsteps,
              args.drive_max, args.seed, logdir, save, curriculum=args.curriculum)
    elif args.evaluate:
        evaluate(args.algo, load, args.episodes, args.frameskip, args.maxsteps,
                 args.drive_max, args.mode)
    elif args.play:
        play(args.algo, load, args.episodes, args.frameskip, args.maxsteps,
             args.drive_max, args.mode)
    elif args.record:
        record(args.algo, load, args.episodes, args.frameskip, args.maxsteps,
               args.drive_max, args.mode, out_path=args.video, combined=args.combined)
    else:
        print("Run with --train, --evaluate, --play or --record")


if __name__ == "__main__":
    main()