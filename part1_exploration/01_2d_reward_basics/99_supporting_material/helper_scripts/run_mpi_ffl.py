import time
import numpy as np
import mujoco
import mujoco.viewer

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

MU0 = 4e-7 * np.pi
XML_PATH = str(__import__("pathlib").Path(__file__).resolve().parent / "../xml_models/mpi_ffl.xml")

# Coil geometry
COIL_RADIUS = 0.04  # meters

# Selection field (gradient) currents (DC-like, anti-Helmholtz)
I_SEL = 60.0  # Amps (slightly reduced so drive has more effect)

# Drive field (bias) currents (AC-like, Helmholtz-like)
I_DRIVE_AMP = 80.0    # Amps (stronger so FFL moves clearly)
DRIVE_FREQ_HZ = 0.3   # Hz

# Force: spring strength towards FFL
K_POS = 12.0          # N/m (stronger pull to FFL)

# Safety: max force magnitude
F_MAX = 8.0           # N

# Sampling range to search FFL along x (within walls)
X_MIN = -0.23
X_MAX =  0.23
N_FFL_SAMPLES = 61    # more samples → smoother FFL


# ------------------------------------------------------------
# Biot–Savart: B field from a circular coil
# ------------------------------------------------------------

def circular_coil_B(point, center, axis, radius, current, n_segments=60):
    """
    Approximate B-field at 'point' from a circular coil using Biot–Savart:
      dB = μ0 I / (4π) * (dl × r_vec) / |r_vec|^3
    """
    point = np.asarray(point, dtype=float)
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)

    # Orthonormal basis e1,e2 spanning the coil plane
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
    for phi in phis:
        r_curr = center + radius * (np.cos(phi) * e1 + np.sin(phi) * e2)
        r_next = center + radius * (np.cos(phi + dphi) * e1 + np.sin(phi + dphi) * e2)
        dl = r_next - r_curr

        r_vec = point - r_curr
        r_norm = np.linalg.norm(r_vec)
        if r_norm < 1e-6:
            continue

        dB = MU0 * current / (4.0 * np.pi) * np.cross(dl, r_vec) / (r_norm ** 3)
        B += dB

    return B


# ------------------------------------------------------------
# Currents in all coils: selection + drive (dynamic voltages)
# ------------------------------------------------------------

def compute_currents(t: float):
    """
    Currents at simulation time t.

    Selection pair (anti-Helmholtz, gradient source):
        sel_left  = +I_SEL
        sel_right = -I_SEL

    Drive pair (Helmholtz-like, time-varying bias):
        drv_left  = I_drive(t)
        drv_right = I_drive(t)

    I_drive(t) = I_DRIVE_AMP * sin(2π f t + φ0)
    """
    # add phase so at t=0 FFL is already shifted (no perfect symmetry start)
    phase = np.pi / 2.0
    I_drive = I_DRIVE_AMP * np.sin(2.0 * np.pi * DRIVE_FREQ_HZ * t + phase)

    return {
        "sel_left":  +I_SEL,
        "sel_right": -I_SEL,
        "drv_left":  I_drive,
        "drv_right": I_drive,
    }


# ------------------------------------------------------------
# Total B-field from ALL coils at a point
# ------------------------------------------------------------

def compute_B_total(point, data, site_ids, currents):
    """
    Compute total Biot–Savart B-field at 'point' from all coils.
    """
    B_total = np.zeros(3, dtype=float)

    for name, site_id in site_ids.items():
        center = data.site_xpos[site_id].copy()
        rot = data.site_xmat[site_id].reshape(3, 3)
        axis = rot[:, 2]

        I = currents[name]
        if abs(I) < 1e-9:
            continue

        B = circular_coil_B(
            point=point,
            center=center,
            axis=axis,
            radius=COIL_RADIUS,
            current=I,
        )
        B_total += B

    return B_total


# ------------------------------------------------------------
# Field-free line position from Bx (Biot–Savart)
# ------------------------------------------------------------

def estimate_ffl_x_from_Bx(z_ref, data, site_ids, currents,
                           x_min=X_MIN, x_max=X_MAX, num_samples=N_FFL_SAMPLES):
    """
    Sample Bx along (x, y=0, z=z_ref) between x_min and x_max
    and return the x where |Bx| is minimal.

    This approximates the field-free line along x, focusing on
    the component of B along the gradient / selection direction.
    """
    xs = np.linspace(x_min, x_max, num_samples)
    best_x = 0.0
    best_val = None

    for x in xs:
        point = np.array([x, 0.0, z_ref])
        B = compute_B_total(point, data, site_ids, currents)
        Bx = B[0]  # x-component of B
        val = abs(Bx)
        if best_val is None or val < best_val:
            best_val = val
            best_x = x

    return best_x, best_val


# ------------------------------------------------------------
# Force model: sphere is attracted towards FFL in x
# ------------------------------------------------------------

def compute_force_to_ffl(sphere_pos, x_ffl):
    """
    Spring-like force that pulls the sphere towards the field-free line:

        F_x = K_POS * (x_ffl - x_sphere)
        F_y = 0
        F_z = 0

    Then clipped to |F| <= F_MAX.
    """
    x = sphere_pos[0]

    Fx = K_POS * (x_ffl - x)
    Fy = 0.0
    Fz = 0.0
    F = np.array([Fx, Fy, Fz], dtype=float)

    # Clip magnitude
    norm = np.linalg.norm(F)
    if norm > F_MAX:
        F *= F_MAX / (norm + 1e-12)

    return F


# ------------------------------------------------------------
# Collision logging (walls & floor)
# ------------------------------------------------------------

_prev_contacts = set()

def log_new_collisions(model, data):
    """
    Print each new collision pair once when it starts.
    """
    global _prev_contacts
    current = set()

    for i in range(data.ncon):
        c = data.contact[i]
        pair = tuple(sorted((c.geom1, c.geom2)))
        current.add(pair)
        if pair not in _prev_contacts:
            name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, pair[0])
            name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, pair[1])
            print(f"New collision: {name1} <-> {name2}")

    _prev_contacts = current


# ------------------------------------------------------------
# Main simulation
# ------------------------------------------------------------

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # IDs
    sphere_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sphere")

    site_ids = {
        "sel_left":  mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "sel_left_center"),
        "sel_right": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "sel_right_center"),
        "drv_left":  mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "drv_left_center"),
        "drv_right": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "drv_right_center"),
    }

    last_print_t = -1.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_walltime = time.time()

        while viewer.is_running():
            step_start = time.time()
            t_sim = data.time

            # Sphere position
            sphere_pos = data.xpos[sphere_body_id].copy()

            # 1) Currents in all coils (selection + drive)  --> dynamic voltages
            currents = compute_currents(t_sim)

            # 2) FFL position from Biot–Savart Bx          --> field-free line from Bx
            z_ref = sphere_pos[2]  # sample at sphere height
            x_ffl, Bx_min = estimate_ffl_x_from_Bx(z_ref, data, site_ids, currents)

            # 3) Force pulling sphere toward FFL           --> sphere follows moving FFL
            F = compute_force_to_ffl(sphere_pos, x_ffl)

            # Apply force
            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[sphere_body_id, 0:3] = F

            # Step physics
            mujoco.mj_step(model, data)

            # Log new collisions (sphere with walls/floor)
            log_new_collisions(model, data)

            # Occasionally print debug info: FFL position and Bx at minimum
            if int(t_sim) != int(last_print_t):
                last_print_t = t_sim
                print(f"t={t_sim:5.2f}  x_ffl={x_ffl:+.3f}  min|Bx|={Bx_min:.3e}  F={F}")

            # Update viewer
            viewer.sync()

            # Real-time pacing
            dt = model.opt.timestep
            to_sleep = dt - (time.time() - step_start)
            if to_sleep > 0:
                time.sleep(to_sleep)

            # Stop after ~60 s
            if time.time() - start_walltime > 450.0:
                break


if __name__ == "__main__":
    main()
