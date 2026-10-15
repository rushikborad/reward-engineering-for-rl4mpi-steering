import argparse
import os
import time
import numpy as np
import mujoco
import mujoco.viewer
import gymnasium as gym
from gymnasium import spaces

# ---- Physical / simulation constants ----
MU0 = 4e-7 * np.pi               # vacuum permeability (for Biot–Savart & force model)
# Resolve easy.xml relative to THIS script so it loads no matter which directory
# you run from (fixes "Error opening file 'easy.xml'" and the VS Code F5 case).
XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environment/easy.xml")

Z_REF = 0.03                     # working plane height (ball + FFP are treated at this z)

# ---- Coil geometry approximation ----
COIL_RADIUS = 0.08               # radius of each ring coil (visual + field model)
N_SEGMENTS = 10                  # segments used to approximate a ring with line elements

# ---- Coil turns (used as I_eff = I * turns) ----
N_TURNS_SEL = 600                # selection coils (static gradient field)
N_TURNS_DRV = 200                # drive coils (agent-controlled currents)

# ---- Selection coil currents (constant; define scanner gradient) ----
I_SEL_X = 300.0
I_SEL_Y = 300.0
I_SEL_Z = 300.0

# ---- Particle / microrobot parameters (force model) ----
PARTICLE_RADIUS = 0.02           # radius used in magnetic + drag force computation
CHI = 5.0                        # effective magnetic susceptibility
ETA = 0.001                      # fluid viscosity for Stokes drag
A_MAX = 50.0                     # max acceleration clamp (stabilizes sim)

# ---- MuJoCo solver settings (match XML timestep) ----
DT = 0.002
ITERATIONS = 200

# ---- FFP (field-free point) estimation parameters ----
FFP_XY_CLIP = 0.30               # clamp FFP position estimate to avoid extreme values
FFP_SMOOTH_ALPHA = 0.85          # low-pass filter for visual FFP marker
FFP_JAC_EPS = 2e-3               # finite-difference step for FFP Jacobian

# ---- RX (receive coil) parameters: creates a "sensor-like" signal ----
RX_RADIUS = 0.12
N_TURNS_RX = 200
RX_AXIS = np.array([0.0, 0.0, 1.0], dtype=float)

# ---- Magnetic moment model (saturating response to B) ----
M_SAT = 1.0e-6                   # saturation dipole magnitude
M_K = 25.0                       # steepness of tanh saturation vs |B|

# ---- Environment bounds and success criteria ----
MAZE_LIMIT = 0.17                # workspace bounds check (outer walls are around this)
# Success = the SPHERE TOUCHES THE TARGET: distance < sphere_radius + target_radius.
SPHERE_R = 0.008                 # sphere geom radius (easy.xml)
TARGET_R = 0.005                 # target geom radius (easy.xml)
TARGET_THRESH = SPHERE_R + TARGET_R   # = 0.013 m (touching contact)

# Spawn near target but not inside success radius (faster RL curriculum)
SPAWN_MIN_DIST = 0.065           # must be > TARGET_THRESH -> not instant success
SPAWN_MAX_DIST = 0.085           # "easy" start still close to target
SPAWN_MARGIN = 0.02              # keep spawn away from outer wall

# ---- Fixed start position (deterministic spawn, same every episode) ----
# If USE_FFP_START is True, the sphere spawns at the zero-current Field-Free Point.
# If False, it spawns at FIXED_START_XY (world coords).
#
# WORKSPACE NOTE (measured empirically, drive_current_max = 240 A):
# The ball settles at an action-dependent equilibrium. Sweeping constant actions
# over the corners of the action square gives a reachable set of roughly
#     x in [-0.13, +0.07],  y in [-0.10, +0.11]
# with |r| ~ 0.08 m comfortably reachable. Targets beyond that envelope (e.g. the
# original 0.10, 0.10 at |r| = 0.141) are physically unreachable and pin success
# at 0% no matter how long you train. Start/target below are inside the envelope.
USE_FFP_START = False
FIXED_START_XY = (-0.020, -0.020)   # deterministic start

# ---- Random start position (episode-to-episode randomisation) ----
# When RANDOM_START is True the sphere spawns at a uniformly random point inside
# an annulus centred on the origin (where the FFP sits at zero current). The
# radius range is kept inside the measured actuation envelope (~0.08 m at 240 A)
# so every sampled start is still solvable, and samples too close to the target
# are rejected so episodes never begin already-successful.
RANDOM_START = True
START_RADIUS_MIN = 0.020            # (legacy origin-shell params; kept for reference)
START_RADIUS_MAX = 0.075
START_MIN_DIST_TO_TARGET = 0.045
# ---- Spawn distance measured FROM THE TARGET (user request) ----
# The random sphere spawns 7 cm up to the workspace-limited max from the target,
# in a random direction.
SPAWN_DIST_MIN = 0.07              # >= 7 cm from the target
SPAWN_DIST_MAX = 0.13              # up to ~13 cm (kept inside the maze walls)

# ---- Improvements for best success rate ----
# Spawn-distance curriculum: start easy (near) and grow the MIN spawn distance out
# to SPAWN_DIST_MIN (7 cm) over the first SPAWN_CURR_FRAC of training. The final
# policy is still evaluated on >= 7 cm spawns, but learns near-spawns first.
SPAWN_CURRICULUM = True
SPAWN_MIN_START  = 0.02            # easy: spawn as close as 2 cm early on
SPAWN_MIN_FINAL  = SPAWN_DIST_MIN  # final: 7 cm (the requirement)
SPAWN_CURR_FRAC  = 0.70            # reach the final min by 70% of training

# Entropy + learning-rate decay: sharpen the policy late so it converges and
# HOLDS its peak instead of drifting (prev run: std stuck ~0.95, peak not held).
ENT_COEF_START = 0.006            # decays linearly to 0 over training
LR_START       = 3e-4            # decays linearly to 0 over training

# Best-checkpoint saving: keep the model at its best rolling success, not the last.
SAVE_BEST = True

# ---- Target position (overrides the position baked into easy.xml) ----
# Set to None to use whatever position the <body name="target"> has in easy.xml.
# (0.060, 0.050) is verified reachable: constant action (+1,+1) drives the ball
# to (+0.063, +0.054) and it settles there.
TARGET_XY = (0.060, 0.050)

# ---- Intermediate success points (waypoints) ----
# Checkpoints placed evenly along the straight line from the fixed start to the
# target. The robot is rewarded for reaching each one (one-time bonus) and is
# shaped toward the next one (distance progress). The final "waypoint" is the
# target itself, which gives the big terminal success bonus.
N_INTERMEDIATE_WAYPOINTS = 2     # (legacy fixed count; ignored when WAYPOINT_SPACING is set)
# ---- Fine intermediate targets: one every 2 mm along the spawn->target line ----
WAYPOINT_SPACING = 0.002         # 2 mm between intermediate targets (user request)
MAX_WAYPOINTS    = 60            # cap (also = number of marker bodies in easy.xml)
WAYPOINT_THRESH = 0.0015         # reach radius per intermediate target (< 2 mm spacing)
WAYPOINT_BONUS = 0.5             # small per-target bonus (many fine targets -> keep sum < terminal 50)

# ---- Best reward: potential-based shaping toward the TARGET (Ng/Harada/Russell 1999) ----
# Direct dense gradient to the goal; provably policy-invariant; no dependence on
# hitting tight waypoints (which broke the old shaping at 1.5 mm threshold).
USE_PBRS = True
PB_GAMMA  = 0.99                 # match RL discount
PB_K_PROG = 20.0                 # progress weight toward target
PB_K_SUCC = 50.0                 # terminal success bonus
PB_K_CTRL = 0.01                 # current/energy penalty
PB_K_VEL  = 0.05                 # velocity penalty near goal (stop-and-hold)
PB_VEL_GATE = 0.03               # activate velocity penalty within 3 cm
PB_WP_BONUS = 0.2                # small optional bonus per intermediate target passed
PB_WP_THRESH = 0.004             # reachable 4 mm threshold for the small bonus (not shaping)


def circular_coil_B(point, center, axis, radius, current, n_segments=N_SEGMENTS):
    """Magnetic field B at 'point' from a circular coil (Biot–Savart, discretized ring)."""
    point = np.asarray(point, dtype=float)
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)  # coil normal unit vector

    # Build an orthonormal basis (e1,e2) spanning the coil plane
    if abs(axis[2]) < 0.9:
        tmp = np.array([0.0, 0.0, 1.0])
    else:
        tmp = np.array([0.0, 1.0, 0.0])

    e1 = np.cross(axis, tmp)
    e1 /= (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(axis, e1)

    # Discretize ring into straight segments
    phis = np.linspace(0.0, 2.0 * np.pi, n_segments, endpoint=False)
    dphi = 2.0 * np.pi / n_segments

    B = np.zeros(3, dtype=float)
    pref = MU0 * current / (4.0 * np.pi)  # Biot–Savart prefactor

    for phi in phis:
        r_curr = center + radius * (np.cos(phi) * e1 + np.sin(phi) * e2)
        r_next = center + radius * (np.cos(phi + dphi) * e1 + np.sin(phi + dphi) * e2)
        dl = r_next - r_curr                   # line element
        r_vec = point - r_curr                 # vector from wire to field point
        r_norm = np.linalg.norm(r_vec)
        if r_norm < 1e-6:
            continue
        B += pref * np.cross(dl, r_vec) / (r_norm ** 3)

    return B


def compute_B_total(point, data, site_ids, coil_axes, currents):
    """Sum B-fields from all coils at a given point using coil center sites from MuJoCo."""
    B_total = np.zeros(3, dtype=float)
    for name, site_id in site_ids.items():
        I = float(currents.get(name, 0.0))      # current assigned to that coil
        if abs(I) < 1e-12:
            continue
        turns = N_TURNS_SEL if name.startswith("sel_") else N_TURNS_DRV
        I_eff = I * turns                       # effective current = current * turns
        center = data.site_xpos[site_id].copy() # coil center in world coordinates
        axis = coil_axes[name]                  # coil axis (normal)
        B_total += circular_coil_B(point, center, axis, COIL_RADIUS, I_eff)
    return B_total


def selection_only(currents):
    """Keep only selection currents (sel_*), zero out drive currents."""
    out = {}
    for k, v in currents.items():
        out[k] = v if k.startswith("sel_") else 0.0
    return out


def drive_only(currents):
    """Keep only drive currents (drv_*), zero out selection currents."""
    out = {}
    for k, v in currents.items():
        out[k] = v if k.startswith("drv_") else 0.0
    return out


def ffp_from_currents_xy(data, site_ids, coil_axes, currents, eps=FFP_JAC_EPS, z=Z_REF):
    """
    Estimate 2D Field-Free-Point (FFP) in the z=z_ref plane.
    Idea: selection coils give spatial gradient, drive coils give offset field.
    Solve J(xy)^T * (B_sel(xy) + B_drv(0)) ≈ 0 for xy (least-squares).
    """
    cur_sel = selection_only(currents)
    cur_drv = drive_only(currents)

    # Drive field evaluated at origin in plane (treated as constant offset)
    B0_drv = compute_B_total(np.array([0.0, 0.0, z], float), data, site_ids, coil_axes, cur_drv)

    def Bsel_xy(x, y):
        return compute_B_total(np.array([x, y, z], float), data, site_ids, coil_axes, cur_sel)

    # Finite difference Jacobian of selection field wrt x,y
    Bpx = Bsel_xy(+eps, 0.0)
    Bmx = Bsel_xy(-eps, 0.0)
    Bpy = Bsel_xy(0.0, +eps)
    Bmy = Bsel_xy(0.0, -eps)

    dBdx = (Bpx - Bmx) / (2.0 * eps)  # ∂B/∂x
    dBdy = (Bpy - Bmy) / (2.0 * eps)  # ∂B/∂y

    J = np.column_stack([dBdx, dBdy]) # 3x2 Jacobian
    JTJ = J.T @ J
    rhs = -(J.T @ B0_drv)

    # tiny regularization in case JTJ is ill-conditioned
    reg = 1e-10 * np.eye(2)
    xy = np.linalg.solve(JTJ + reg, rhs)

    # keep within reasonable workspace
    xy[0] = float(np.clip(xy[0], -FFP_XY_CLIP, FFP_XY_CLIP))
    xy[1] = float(np.clip(xy[1], -FFP_XY_CLIP, FFP_XY_CLIP))

    # field at the estimated FFP location (for logging/diagnostics)
    B_at = compute_B_total(np.array([xy[0], xy[1], z], float), data, site_ids, coil_axes, currents)
    return xy.astype(float), B_at


def grad_B2_3d(point, data, site_ids, coil_axes, currents, eps=2e-3):
    """Numerical gradient of |B|^2 at 'point' (used for force: ∇|B|^2)."""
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
    """
    Magnetic + viscous drag force on the ball (microrobot proxy).
    Uses simple model: F_mag = (chi*V/(2*mu0)) * ∇|B|^2, plus Stokes drag.
    """
    V = (4.0 / 3.0) * np.pi * (PARTICLE_RADIUS ** 3)  # particle volume
    Kphys = (CHI * V) / MU0                            # susceptibility scaling
    gB2 = grad_B2_3d(ball_pos, data, site_ids, coil_axes, currents, eps=2e-3)
    F_mag = 0.5 * Kphys * gB2
    F_mag[2] = 0.0                                     # constrain to XY plane

    stokes_c = 6.0 * np.pi * ETA * PARTICLE_RADIUS     # Stokes drag coefficient
    F_drag = -stokes_c * ball_vel
    F_drag[2] = 0.0

    F = F_mag + F_drag

    # clamp force to avoid instability (limits acceleration)
    F_max = mass * A_MAX
    n = float(np.linalg.norm(F))
    if n > F_max:
        F *= F_max / (n + 1e-12)
    return F, gB2


def magnetic_moment_from_B(B):
    """Dipole moment aligned with B, saturating with field magnitude."""
    Bn = float(np.linalg.norm(B))
    if Bn < 1e-12:
        return np.zeros(3, dtype=float)
    u = B / Bn
    mag = float(M_SAT * np.tanh(M_K * Bn))  # smooth saturation curve
    return mag * u


def rx_sensitivity_B(point, rx_center, rx_axis=RX_AXIS):
    """Field at 'point' produced by a unit-current RX coil (used as sensitivity function)."""
    I_eff = 1.0 * float(N_TURNS_RX)  # unit current scaled by turns
    return circular_coil_B(point, rx_center, rx_axis, RX_RADIUS, I_eff)


class MPIScannerEnv(gym.Env):
    """Gymnasium environment: RL controls drive currents to move ball to target."""
    metadata = {"render_modes": ["human", "none"], "render_fps": 60}

    def __init__(self, render_mode="none", frame_skip=2, max_steps=300, drive_current_max=240.0,
                 start_xy=None, target_xy=None, random_start=None):
        super().__init__()
        self.render_mode = render_mode
        self.frame_skip = int(frame_skip)           # MuJoCo steps per RL step
        self.max_steps = int(max_steps)             # episode length cap
        self.drive_current_max = float(drive_current_max)  # max |drive current| per axis

        # Per-run overrides for the fixed start and the target (fall back to module constants)
        self.start_xy = np.array(FIXED_START_XY if start_xy is None else start_xy, dtype=float)
        # Randomised spawn: falls back to the module constant unless overridden
        self.random_start = bool(RANDOM_START if random_start is None else random_start)
        _tgt = TARGET_XY if target_xy is None else target_xy
        self.target_override = None if _tgt is None else np.array(_tgt, dtype=float)

        # Load MuJoCo model and data
        self.model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        # IDs for quick access (bodies defined in XML)
        self.sphere_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")

        # Move the (jointless) target body to the requested world position. Done on the
        # model, so the green marker in the viewer and the reward agree by construction.
        if self.target_override is not None:
            self.model.body_pos[self.target_body_id][0] = float(self.target_override[0])
            self.model.body_pos[self.target_body_id][1] = float(self.target_override[1])
        self.rx_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "rx_ring")

        self.sphere_mass = float(self.model.body_mass[self.sphere_body_id])

        # Slide joints are relative to the body's base position in the model
        self.sphere_base_xy = self.model.body_pos[self.sphere_body_id][:2].copy()

        # Sphere slide joints (used to read/write qpos and apply forces)
        self.j_sx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_x")
        self.j_sy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "sphere_slide_y")
        self.qadr_sx = int(self.model.jnt_qposadr[self.j_sx])  # qpos index for x slide
        self.qadr_sy = int(self.model.jnt_qposadr[self.j_sy])  # qpos index for y slide
        self.dof_sx = int(self.model.jnt_dofadr[self.j_sx])    # dof index for x velocity/force
        self.dof_sy = int(self.model.jnt_dofadr[self.j_sy])

        # FFP marker joints (visual indicator body)
        self.jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_x")
        self.jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_y")
        self.jz = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ffp_slide_z")
        self.qadr_x = int(self.model.jnt_qposadr[self.jx])
        self.qadr_y = int(self.model.jnt_qposadr[self.jy])
        self.qadr_z = int(self.model.jnt_qposadr[self.jz])

        # Coil center sites (defined in XML) -> used to compute coil fields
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

        # Coil axes (normal vectors) used in field computation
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

        # Actions: 2D drive currents (x-drive, y-drive), normalized to [-1,1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation:
        #   [ball_xy, ball_vxy, ffp_xy, rel_to_target, u_rx, normalized_drive_currents,
        #    rel_to_next_waypoint, fraction_of_waypoints_remaining]
        # The last 3 numbers are what let the policy "know" the current intermediate
        # success point in addition to the final target.
        obs_dim = 2 + 2 + 2 + 2 + 1 + 2 + 2 + 1
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.viewer = None

        # Current drive values (in Amps)
        self.I_drive_x = 0.0
        self.I_drive_y = 0.0

        # FFP estimate (command) and smoothed value (for visualization marker)
        self.ffp_xy = np.zeros(2, dtype=float)
        self.ffp_vis = np.zeros(2, dtype=float)

        # RX signal state (flux + its time derivative)
        self.prev_flux = 0.0
        self.prev_t = 0.0
        self.u_rx = 0.0

        # Episode bookkeeping (reward shaping)
        self.steps = 0
        self._target_xy = np.zeros(2, dtype=float)
        # curriculum-controlled minimum spawn distance (starts easy, grows to 7 cm)
        self.spawn_dist_min = float(SPAWN_MIN_START if SPAWN_CURRICULUM else SPAWN_DIST_MIN)
        self._prev_dist = None
        self._prev_action = np.zeros(2, dtype=float)

        # Waypoint (intermediate success point) bookkeeping
        self._waypoints = np.zeros((1, 2), dtype=float)  # rebuilt each reset; last row = target
        self._wp_idx = 0                                  # index of the next waypoint to reach
        self._wp_reached = np.zeros(1, dtype=bool)
        self._prev_wp_dist = None                         # shaping baseline to current waypoint

        # Optional visual waypoint markers in the XML (bodies "wp0", "wp1", ...).
        # Discovered by name; if they aren't in easy.xml the code still works,
        # the checkpoints just won't be drawn.
        self.wp_marker_adr = []  # list of (qadr_x, qadr_y) for each marker joint pair
        i = 0
        while True:
            jxn = f"wp{i}_slide_x"
            jyn = f"wp{i}_slide_y"
            jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jxn)
            jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jyn)
            if jx < 0 or jy < 0:
                break
            self.wp_marker_adr.append(
                (int(self.model.jnt_qposadr[jx]), int(self.model.jnt_qposadr[jy]))
            )
            i += 1

        mujoco.mj_forward(self.model, self.data)

    def _currents_from_action(self, action):
        """Map RL action (ax,ay) in [-1,1] to coil currents dict."""
        ax = float(np.clip(action[0], -1.0, 1.0))
        ay = float(np.clip(action[1], -1.0, 1.0))
        self.I_drive_x = ax * self.drive_current_max
        self.I_drive_y = ay * self.drive_current_max

        # Selection coils: opposite current pairs to create gradient
        # Drive coils: same current on + and - coils to create offset field
        currents = {
            "sel_x_neg": +I_SEL_X, "sel_x_pos": -I_SEL_X,
            "sel_y_neg": +I_SEL_Y, "sel_y_pos": -I_SEL_Y,
            "sel_z_neg": +I_SEL_Z, "sel_z_pos": -I_SEL_Z,
            "drv_x_neg": self.I_drive_x, "drv_x_pos": self.I_drive_x,
            "drv_y_neg": self.I_drive_y, "drv_y_pos": self.I_drive_y,
            "drv_z_neg": 0.0, "drv_z_pos": 0.0,  # z drive unused in this 2D task
        }
        return currents

    def _get_ball_state(self):
        """Ball (x,y) from world coords + (vx,vy) from slide joint velocities."""
        p = self.data.xpos[self.sphere_body_id]
        x = float(p[0])
        y = float(p[1])
        vx = float(self.data.qvel[self.dof_sx])
        vy = float(self.data.qvel[self.dof_sy])
        return np.array([x, y], dtype=float), np.array([vx, vy], dtype=float)

    def _get_target_xy(self):
        """Target position in world coordinates."""
        p = self.data.xpos[self.target_body_id]
        return np.array([float(p[0]), float(p[1])], dtype=float)

    def _build_waypoints(self, start_xy, target_xy):
        """
        Intermediate targets placed every WAYPOINT_SPACING (2 mm) along the straight
        line from the spawn to the target. The last row is the target itself.
        Count is derived from the distance (capped at MAX_WAYPOINTS).
        """
        start = np.asarray(start_xy, dtype=float)
        target = np.asarray(target_xy, dtype=float)
        dist = float(np.linalg.norm(target - start))
        n = int(round(dist / WAYPOINT_SPACING)) - 1      # intermediate targets only
        n = max(1, min(n, int(MAX_WAYPOINTS)))
        pts = []
        for k in range(1, n + 1):
            frac = k / (n + 1)
            pts.append(start + frac * (target - start))
        pts.append(target)
        return np.array(pts, dtype=float)

    def _place_waypoint_markers(self):
        """Move visual marker bodies (if present in the XML) onto the intermediate waypoints."""
        if not self.wp_marker_adr:
            return
        # Only intermediate waypoints (exclude the final target row) get markers
        n_inter = max(0, len(self._waypoints) - 1)
        for i, (qx, qy) in enumerate(self.wp_marker_adr):
            if i < n_inter:
                self.data.qpos[qx] = float(self._waypoints[i][0])
                self.data.qpos[qy] = float(self._waypoints[i][1])
            else:
                # park unused markers far off-screen so they don't clutter the view
                self.data.qpos[qx] = 10.0
                self.data.qpos[qy] = 10.0

    def _compute_rx_signal(self, currents):
        """
        Simple MPI-like receive signal:
        flux = m(B_ball) · B_rx_sensitivity(ball_pos)
        u_rx is -d(flux)/dt (induced voltage proxy).
        """
        rx_center = self.data.xpos[self.rx_body_id].copy()
        ball_pos = self.data.xpos[self.sphere_body_id].copy()
        B_ball = compute_B_total(ball_pos, self.data, self.site_ids, self.coil_axes, currents)
        m = magnetic_moment_from_B(B_ball)
        B_rx = rx_sensitivity_B(ball_pos, rx_center, RX_AXIS)
        flux = float(np.dot(m, B_rx))

        # numerical derivative for induced signal proxy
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
        """Build observation vector used by PPO policy."""
        ball_xy, ball_v = self._get_ball_state()
        rel = self._target_xy - ball_xy

        # Vector from the ball to the current (next unreached) waypoint, and how many
        # intermediate waypoints are still left — this is how the policy "knows" the
        # intermediate success point in addition to the final target.
        next_wp = self._waypoints[min(self._wp_idx, len(self._waypoints) - 1)]
        rel_wp = next_wp - ball_xy
        n_inter = max(1, len(self._waypoints) - 1)
        remaining_frac = float(np.sum(~self._wp_reached[:-1])) / n_inter

        obs = np.array([
            ball_xy[0], ball_xy[1],
            ball_v[0], ball_v[1],
            self.ffp_vis[0], self.ffp_vis[1],
            rel[0], rel[1],
            self.u_rx,
            self.I_drive_x / self.drive_current_max,  # normalized currents (helps learning)
            self.I_drive_y / self.drive_current_max,
            rel_wp[0], rel_wp[1],                     # ball -> next waypoint
            remaining_frac,                           # fraction of intermediate points left
        ], dtype=np.float32)
        return obs

    def set_spawn_dist_min(self, value):
        """Spawn-distance curriculum: grow the minimum spawn distance toward 7 cm."""
        self.spawn_dist_min = float(np.clip(value, SPAWN_MIN_START, SPAWN_DIST_MAX - 0.01))

    def _sample_random_start(self, target_xy):
        """
        Spawn the sphere at a random distance in [SPAWN_DIST_MIN, SPAWN_DIST_MAX]
        (7 cm .. max) from the TARGET, in a uniformly random direction, clipped to
        stay inside the maze walls. Guarantees the requested sphere->target gap.
        """
        wall = MAZE_LIMIT - 0.02
        tgt = np.asarray(target_xy, dtype=float)
        spawn_min = float(getattr(self, "spawn_dist_min", SPAWN_DIST_MIN))  # curriculum-controlled
        for _ in range(400):
            ang = self.np_random.uniform(0.0, 2.0 * np.pi)
            d = self.np_random.uniform(spawn_min, SPAWN_DIST_MAX)
            p = tgt + d * np.array([np.cos(ang), np.sin(ang)], dtype=float)
            if abs(p[0]) > wall or abs(p[1]) > wall:
                continue
            return p
        # fallback: push the min distance along -x from the target, clipped
        p = tgt + np.array([spawn_min, 0.0])
        return np.clip(p, -wall, wall)

    def _sample_spawn_near_target_not_success(self, target_xy):
        """Sample initial ball pose near target (curriculum), but outside success radius."""
        for _ in range(200):
            dx = float(self.np_random.uniform(-SPAWN_MAX_DIST, SPAWN_MAX_DIST))
            dy = float(self.np_random.uniform(-SPAWN_MAX_DIST, SPAWN_MAX_DIST))
            d = float(np.hypot(dx, dy))
            if d < SPAWN_MIN_DIST or d > SPAWN_MAX_DIST:
                continue
            x = float(target_xy[0] + dx)
            y = float(target_xy[1] + dy)

            # keep away from walls so we don't immediately terminate
            x = float(np.clip(x, -MAZE_LIMIT + SPAWN_MARGIN, MAZE_LIMIT - SPAWN_MARGIN))
            y = float(np.clip(y, -MAZE_LIMIT + SPAWN_MARGIN, MAZE_LIMIT - SPAWN_MARGIN))

            # ensure still not inside success threshold after clipping
            if float(np.hypot(x - target_xy[0], y - target_xy[1])) >= SPAWN_MIN_DIST:
                return x, y

        # fallback if sampling fails
        return float(target_xy[0] + SPAWN_MIN_DIST), float(target_xy[1])

    def reset(self, seed=None, options=None):
        """Reset episode state: respawn ball + recompute initial FFP and RX signal."""
        super().reset(seed=seed)

        # Reset MuJoCo data in-place (keeps viewer references valid instead of
        # replacing self.data, which would desync/crash an active passive viewer)
        mujoco.mj_resetData(self.model, self.data)
        self.model.opt.timestep = float(DT)
        self.model.opt.iterations = int(ITERATIONS)

        # Reset FFP marker in plane
        self.data.qpos[self.qadr_x] = 0.0
        self.data.qpos[self.qadr_y] = 0.0
        self.data.qpos[self.qadr_z] = float(Z_REF)

        self.data.qvel[:] = 0.0
        self.I_drive_x = 0.0
        self.I_drive_y = 0.0
        self.ffp_xy[:] = 0.0
        self.ffp_vis[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Target in world coordinates (fixed — read once from the static XML body)
        self._target_xy = self._get_target_xy()

        # Compute initial FFP from zero-action (baseline) coil currents BEFORE
        # placing the sphere, so we can spawn the sphere exactly at the FFP.
        zero_currents = self._currents_from_action(np.array([0.0, 0.0], dtype=np.float32))
        ffp_cmd, _ = ffp_from_currents_xy(self.data, self.site_ids, self.coil_axes, zero_currents, z=Z_REF)

        # Choose the start position for the sphere this episode.
        #   RANDOM_START  -> uniformly random point in the reachable annulus
        #   USE_FFP_START -> the zero-current FFP (origin)
        #   otherwise     -> the fixed world coordinate self.start_xy
        SPHERE_WALL_MARGIN = 0.02
        if self.random_start:
            start_xy = self._sample_random_start(self._target_xy)
        elif USE_FFP_START:
            start_xy = ffp_cmd
        else:
            start_xy = np.asarray(self.start_xy, dtype=float)
        spawn_world_x = float(np.clip(start_xy[0], -MAZE_LIMIT + SPHERE_WALL_MARGIN, MAZE_LIMIT - SPHERE_WALL_MARGIN))
        spawn_world_y = float(np.clip(start_xy[1], -MAZE_LIMIT + SPHERE_WALL_MARGIN, MAZE_LIMIT - SPHERE_WALL_MARGIN))

        # Convert world spawn to joint coordinates (relative to model base)
        self.data.qpos[self.qadr_sx] = float(spawn_world_x) - float(self.sphere_base_xy[0])
        self.data.qpos[self.qadr_sy] = float(spawn_world_y) - float(self.sphere_base_xy[1])
        self.data.qvel[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Reset RX state
        self.prev_flux = 0.0
        self.prev_t = float(self.data.time)
        self.u_rx = 0.0
        self.steps = 0

        # Initialize currents with zero action
        currents = self._currents_from_action(np.array([0.0, 0.0], dtype=np.float32))

        # Initial FFP estimate (and marker) — reuse the value already computed above
        self.ffp_xy = ffp_cmd.copy()
        self.ffp_vis = ffp_cmd.copy()

        # Initialize RX signal
        self._compute_rx_signal(currents)

        # Physical sphere position now that it's spawned
        ball_xy, _ = self._get_ball_state()

        # Build the intermediate success points along start -> target and reset
        # the waypoint tracker. The last waypoint is the target itself.
        self._waypoints = self._build_waypoints(ball_xy, self._target_xy)
        self._wp_reached = np.zeros(len(self._waypoints), dtype=bool)
        self._wp_idx = 0

        # If the sphere happens to already be within reach of the first waypoint(s)
        # (e.g. start is very close to target), mark those as reached up front so we
        # don't hand out their bonus for free and shape toward a point behind us.
        while (self._wp_idx < len(self._waypoints) - 1 and
               float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy)) < WAYPOINT_THRESH):
            self._wp_reached[self._wp_idx] = True
            self._wp_idx += 1

        # Draw the checkpoints in the viewer (if marker bodies exist in the XML)
        self._place_waypoint_markers()
        mujoco.mj_forward(self.model, self.data)

        # Shaping baselines: distance to the current waypoint (drives the reward)
        # and distance to the final target (kept for logging the "progress" field).
        self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy))
        self._prev_dist = float(np.linalg.norm(self._target_xy - ball_xy))
        self._prev_action[:] = 0.0

        return self._obs(), {}

    def step(self, action):
        """One RL step: action -> currents -> force -> MuJoCo steps -> reward/termination."""
        self.steps += 1
        action = np.asarray(action, dtype=np.float32)
        currents = self._currents_from_action(action)

        # Compute (estimated) FFP location from currents (mainly for visualization/diagnostics)
        ffp_cmd, B_ffp = ffp_from_currents_xy(self.data, self.site_ids, self.coil_axes, currents, z=Z_REF)
        self.ffp_xy = ffp_cmd.copy()
        self.ffp_vis = (1.0 - FFP_SMOOTH_ALPHA) * self.ffp_vis + FFP_SMOOTH_ALPHA * self.ffp_xy

        # Physics integration: apply magnetic force on sphere slide DOFs
        for _ in range(self.frame_skip):
            ball_pos_pre = self.data.xpos[self.sphere_body_id].copy()
            vx_pre = float(self.data.qvel[self.dof_sx])
            vy_pre = float(self.data.qvel[self.dof_sy])
            ball_vel_pre = np.array([vx_pre, vy_pre, 0.0], dtype=float)

            F, _ = compute_magnetic_force(
                ball_pos_pre, ball_vel_pre, self.sphere_mass,
                self.data, self.site_ids, self.coil_axes, currents
            )

            # Apply external generalized forces to the slide joints
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self.dof_sx] = float(F[0])
            self.data.qfrc_applied[self.dof_sy] = float(F[1])

            mujoco.mj_step(self.model, self.data)

        # Move FFP marker body (purely visual)
        self.data.qpos[self.qadr_x] = float(self.ffp_vis[0])
        self.data.qpos[self.qadr_y] = float(self.ffp_vis[1])
        self.data.qpos[self.qadr_z] = float(Z_REF)
        # Keep the waypoint markers pinned on their checkpoints (visual only)
        self._place_waypoint_markers()
        mujoco.mj_forward(self.model, self.data)

        # Update receive signal proxy
        self._compute_rx_signal(currents)

        # Compute termination conditions based on the physical sphere's position
        # (the FFP is only used to set the sphere's spawn position each episode —
        # the reward and success/failure conditions always track the actual sphere)
        ball_xy, ball_v = self._get_ball_state()
        dist = float(np.linalg.norm(self._target_xy - ball_xy))

        out_of_bounds = (abs(ball_xy[0]) > MAZE_LIMIT) or (abs(ball_xy[1]) > MAZE_LIMIT)
        success = dist < TARGET_THRESH
        timeout = self.steps >= self.max_steps

        # ---- Waypoint-aware reward shaping ----
        # Shape toward the CURRENT (next unreached) waypoint rather than straight at
        # the target. When the sphere reaches an intermediate waypoint it gets a
        # one-time bonus and we advance to the next one, re-anchoring the shaping
        # baseline so there's no artificial reward spike from the distance jump.
        cur_wp = self._waypoints[self._wp_idx]
        dist_wp = float(np.linalg.norm(cur_wp - ball_xy))

        # potential-style shaping: reward the reduction in distance to current waypoint
        progress_wp = float(self._prev_wp_dist - dist_wp)
        self._prev_wp_dist = dist_wp

        waypoint_bonus = 0.0
        is_final = (self._wp_idx == len(self._waypoints) - 1)
        if (not is_final) and (not self._wp_reached[self._wp_idx]) and (dist_wp < WAYPOINT_THRESH):
            # reached an intermediate success point
            self._wp_reached[self._wp_idx] = True
            waypoint_bonus = WAYPOINT_BONUS
            self._wp_idx += 1
            # re-anchor shaping baseline to the next waypoint
            self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy))

        # progress toward final target (kept only for logging/diagnostics)
        progress = float(self._prev_dist - dist)
        self._prev_dist = dist

        # Penalties: large currents, jerky control, and high speed
        act_pen = float(action[0] * action[0] + action[1] * action[1])
        smooth_pen = float(np.sum((action.astype(float) - self._prev_action) ** 2))
        self._prev_action = action.astype(float).copy()
        vel_pen = float(ball_v[0] * ball_v[0] + ball_v[1] * ball_v[1])

        # Dense shaping now follows the current waypoint (10x), plus one-time
        # intermediate bonuses, plus the big terminal bonus at the target.
        if USE_PBRS:
            # --- BEST reward: potential-based shaping straight to the target ---
            shaped = float(self._prev_dist - PB_GAMMA * dist)   # d - gamma*d'  (policy-invariant)
            reward = PB_K_PROG * shaped
            reward -= PB_K_CTRL * act_pen
            if dist < PB_VEL_GATE:
                reward -= PB_K_VEL * vel_pen                     # encourage stop-and-hold near goal
            # small optional credit for passing intermediate targets (reachable 4 mm), not shaping
            if (not is_final) and (not self._wp_reached[self._wp_idx]) and (dist_wp < PB_WP_THRESH):
                self._wp_reached[self._wp_idx] = True
                reward += PB_WP_BONUS
                self._wp_idx += 1
                self._prev_wp_dist = float(np.linalg.norm(self._waypoints[self._wp_idx] - ball_xy))
            if success:
                reward += PB_K_SUCC
            if out_of_bounds:
                reward -= 50.0
            reward = reward / 50.0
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
        """Launch MuJoCo passive viewer and sync each step."""
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            try:
                self.viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_SITES] = 0
            except Exception:
                pass
        try:
            self.viewer.sync()
        except Exception:
            # Viewer window was closed or crashed; drop it and recreate next call
            self.viewer = None

    def close(self):
        """Close viewer and renderer cleanly — safe against missing attributes."""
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
    """Factory for SB3 VecEnv (each call returns a new env)."""
    def _thunk():
        return MPIScannerEnv(render_mode=render_mode, frame_skip=frameskip, max_steps=maxsteps, drive_current_max=drive_max)
    return _thunk


def train_ppo(total_timesteps, log_dir, frameskip, maxsteps, drive_max, seed, save_path):
    """Train PPO on MPIScannerEnv and log custom diagnostics."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.callbacks import BaseCallback

    os.makedirs(log_dir, exist_ok=True)

    env = DummyVecEnv([make_env("none", frameskip, maxsteps, drive_max)])
    env = VecMonitor(env)

    class PrintAndLogCallback(BaseCallback):
        """Logs 'dist', 'u_rx', and |B@FFP| and prints rolling success stats."""
        def __init__(self, print_every_steps=5000, total_timesteps=1, save_path="model.zip"):
            super().__init__()
            self.print_every_steps = int(print_every_steps)
            self.total_timesteps = int(total_timesteps)
            self.save_path = save_path
            self.last_print = 0
            self.last_time = time.time()
            self.ep_success = []
            self.ep_dist_end = []
            self.ep_wp = []
            self.best_success = -1.0

        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            dones = self.locals.get("dones", None)

            # ---- progress fraction over training ----
            frac = min(1.0, self.num_timesteps / max(1, self.total_timesteps))

            # ---- spawn-distance curriculum: grow min spawn 2 cm -> 7 cm ----
            if SPAWN_CURRICULUM:
                cf = min(1.0, frac / SPAWN_CURR_FRAC)
                sm = SPAWN_MIN_START + cf * (SPAWN_MIN_FINAL - SPAWN_MIN_START)
                self.training_env.env_method("set_spawn_dist_min", sm)

            # ---- entropy-coefficient decay: ENT_COEF_START -> 0 ----
            try:
                self.model.ent_coef = float(ENT_COEF_START * (1.0 - frac))
            except Exception:
                pass

            # record per-step diagnostics
            if infos:
                for info in infos:
                    if isinstance(info, dict) and "dist" in info:
                        self.logger.record("custom/dist", float(info["dist"]))
                        self.logger.record("custom/u_rx", float(info.get("u_rx", 0.0)))
                        self.logger.record("custom/B_ffp_norm", float(info.get("|B@FFP|", 0.0)))

            # record per-episode outcome
            if dones is not None and infos:
                for d, info in zip(dones, infos):
                    if d and isinstance(info, dict):
                        self.ep_success.append(1.0 if info.get("success", False) else 0.0)
                        self.ep_dist_end.append(float(info.get("dist", np.nan)))
                        self.ep_wp.append(float(info.get("waypoints_reached", 0)))

            # rolling stats -> TensorBoard (this is the 70% number you're tracking)
            if len(self.ep_success) > 0:
                roll = float(np.mean(self.ep_success[-50:]))
                self.logger.record("custom/success_rate_50", roll)
                self.logger.record("custom/final_dist_50", float(np.nanmean(self.ep_dist_end[-50:])))
                # ---- best-checkpoint saving: keep the peak model, not the last ----
                if SAVE_BEST and len(self.ep_success) >= 50 and roll > self.best_success:
                    self.best_success = roll
                    best_path = self.save_path.replace(".zip", "") + "_best.zip"
                    self.model.save(best_path)
                    self.logger.record("custom/best_success_50", roll)
            if len(self.ep_wp) > 0:
                self.logger.record("custom/waypoints_reached_50", float(np.mean(self.ep_wp[-50:])))

            # periodic console print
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
                print(
                    f"steps={self.num_timesteps} sps={sps:.1f} "
                    f"success_rate(50)={succ_rate:.2f} mean_final_dist(50)={dist_mean:.3f} "
                    f"waypoints(50)={wp_mean:.2f}{flag}",
                    flush=True
                )

            return True

    # Linear learning-rate decay: LR_START -> 0 over training (progress goes 1->0)
    lr_schedule = lambda progress_remaining: LR_START * progress_remaining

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
        learning_rate=lr_schedule,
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
    """
    Run complete episodes with the trained policy and write them to an MP4.

    Renders offscreen (no viewer window needed), capturing one frame per env
    step, so the whole episode from spawn to termination ends up in the file.
    """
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

    # Hide sites so the green target geom isn't double-drawn (matches the viewer)
    # Hide sites so the green target geom isn't double-drawn (matches the viewer).
    # Site visibility is controlled by the sitegroup mask, not a mjVIS_* flag.
    scene_opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(scene_opt)
    try:
        scene_opt.sitegroup[:] = 0
    except Exception:
        pass

    # Top-down camera: the task is planar, so this shows the trajectory clearly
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
            frames.append(grab())              # spawn frame
            steps = 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                frames.append(grab())
                if terminated or truncated:
                    break
            # hold the final frame ~1 s so the outcome is visible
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


def play_ppo(model_path, frameskip, maxsteps, drive_max):
    """Load trained PPO model and run it in the MuJoCo viewer."""
    import time
    from stable_baselines3 import PPO

    STEP_DT     = frameskip * DT
    HOLD_AT_END = 3.0

    print(f"\nLoading model: {model_path}", flush=True)
    model = PPO.load(model_path)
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
    """
    Record ALL episodes of the trained policy to a single MP4 file.

    Runs episode after episode until total_steps is reached.
    No viewer window needed — fully headless rendering.

    Arguments
    ---------
    model_path  : path to ppo_mpi_scanner.zip
    frameskip   : MuJoCo steps per RL step (default 2)
    maxsteps    : max steps per episode (default 500)
    drive_max   : max drive current (default 240.0)
    total_steps : how many steps to record (default 100,000)
    output_path : output filename (default full_simulation.mp4)
    width/height: video resolution (default 640x480)
    fps         : output video fps (default 30)
    speed       : playback speed multiplier (default 3x)
                  1 = real-time (~6-7 min video)
                  3 = 3x faster (~2 min video) ← recommended
                  6 = 6x faster (~1 min video)
    """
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
    # One frame is written per `speed` env steps, so frames = total_steps / speed
    est_frames = max(1, int(total_steps / max(1, speed)))
    est_vid_min = est_frames / float(fps) / 60.0
    est_render_min = total_steps / 40.0 / 60.0   # ~40 rendered steps/s, rough
    print(f"Estimated video duration: ~{est_vid_min:.1f} min ({est_frames:,} frames)", flush=True)
    print(f"Estimated render time:    ~{est_render_min:.0f} min", flush=True)
    print("=" * 60, flush=True)

    # ── Load model ────────────────────────────────────────────────────
    model = PPO.load(model_path)

    # ── Headless environment ──────────────────────────────────────────
    env = MPIScannerEnv(
        render_mode="none",
        frame_skip=frameskip,
        max_steps=maxsteps,
        drive_current_max=drive_max,
    )

    # ── MuJoCo offscreen renderer ─────────────────────────────────────
    renderer = mujoco.Renderer(env.model, height=height, width=width)
    camera   = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type      = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance  = 0.85
    camera.azimuth   = 180
    camera.elevation = -55
    # Aim at the midpoint of the workspace (origin) and the current target,
    # so the view follows TARGET_XY instead of a hard-coded old position.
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

        # Episode + step info
        cv2.putText(frame, f"Episode {ep_num}",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)
        cv2.putText(frame, f"Step (ep): {ep_step}   Total: {step_total:,}",
            (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1)
        cv2.putText(frame, f"Dist to target: {dist:.4f} m  (goal < 0.02 m)",
            (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200,200,200), 1)

        # Progress bar
        bx, by, bw, bh = 10, 84, w - 20, 10
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (50,50,50), -1)
        fill = int(bw * min(step_total / total_steps, 1.0))
        cv2.rectangle(frame, (bx, by), (bx+fill, by+bh), (50,200,100), -1)
        pct = step_total / total_steps * 100
        cv2.putText(frame, f"{pct:.1f}% of {total_steps//1000}K steps",
            (bx + bw//2 - 55, by + bh + 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180,180,180), 1)

        # Success rate top-right
        rate = successes / total_eps * 100 if total_eps > 0 else 0.0
        cv2.putText(frame,
            f"Success: {successes}/{total_eps} = {rate:.1f}%",
            (w - 250, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

        # Result label bottom-right
        if success:
            label, col = "SUCCESS", (0, 230, 0)
        elif failed:
            label, col = "FAILED", (60, 60, 255)
        else:
            label, col = "Running...", (0, 200, 255)
        cv2.putText(frame, label,
            (w - 180, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.82, col, 2)

        return frame

    # ── Video writer ──────────────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"ERROR: Cannot open video writer for {output_path}", flush=True)
        env.close()
        return

    # ── Recording loop ────────────────────────────────────────────────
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

            # Spawn frame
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

                # Write 1 frame every `speed` steps
                if step_total % speed == 0:
                    frame = grab_frame()
                    frame = draw_overlay(
                        frame, step_total, total_eps, ep_step, dist,
                        success,
                        (truncated and not success) or oob,
                        successes, total_eps)
                    writer.write(frame)
                    total_frames += 1

                # Progress print every 5000 steps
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

                    # Freeze final frame for 1 second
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

    # ── Summary ───────────────────────────────────────────────────────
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
    """CLI entry point: --train, --play, or --video."""
    p = argparse.ArgumentParser()
    p.add_argument("--train",     action="store_true", help="Run PPO training")
    p.add_argument("--play",      action="store_true", help="Run in MuJoCo viewer (interactive)")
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
    p.add_argument("--save",      type=str,   default="ppo_mpi_scanner.zip")
    p.add_argument("--load",      type=str,   default="ppo_mpi_scanner.zip")
    # Video-specific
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

    # Apply --start/--target overrides globally. Every env is constructed with
    # start_xy=None/target_xy=None, so they read these module constants — one place
    # to change, and it covers --train, --play and --video alike.
    global FIXED_START_XY, TARGET_XY, RANDOM_START
    if args.start is not None:
        FIXED_START_XY = (float(args.start[0]), float(args.start[1]))
        # An explicit --start implies a deterministic spawn unless --random_start was given
        if args.random_start is None:
            RANDOM_START = False
    if args.target is not None:
        TARGET_XY = (float(args.target[0]), float(args.target[1]))
    if args.random_start is not None:
        RANDOM_START = bool(args.random_start)
    print(f"[spawn] random_start={RANDOM_START}"
          + ("" if RANDOM_START else f" fixed_start={FIXED_START_XY}")
          + (f" annulus=[{START_RADIUS_MIN:.3f}, {START_RADIUS_MAX:.3f}] m" if RANDOM_START else ""))

    # Workspace sanity check. Measured at 240 A: the ball's reachable radius is ~0.08 m
    # (the FFP itself only reaches ~0.024 m, but the ball travels well past it). A target
    # beyond the reachable envelope can NEVER be hit, which shows up as a permanent 0%
    # success rate, so warn loudly instead of failing silently for hours.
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
        print("Example: python ppo_mpi_scanner.py --video --load ppo_mpi_scanner.zip", flush=True)


if __name__ == "__main__":
    main()