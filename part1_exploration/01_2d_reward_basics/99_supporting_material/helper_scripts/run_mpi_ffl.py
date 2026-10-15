import time
import numpy as np
import mujoco
import mujoco.viewer


MU0 = 4e-7 * np.pi
XML_PATH = str(__import__("pathlib").Path(__file__).resolve().parent / "../xml_models/mpi_ffl.xml")

COIL_RADIUS = 0.04

I_SEL = 60.0

I_DRIVE_AMP = 80.0
DRIVE_FREQ_HZ = 0.3

K_POS = 12.0

F_MAX = 8.0

X_MIN = -0.23
X_MAX =  0.23
N_FFL_SAMPLES = 61


def circular_coil_B(point, center, axis, radius, current, n_segments=60):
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


def compute_currents(t: float):
    phase = np.pi / 2.0
    I_drive = I_DRIVE_AMP * np.sin(2.0 * np.pi * DRIVE_FREQ_HZ * t + phase)

    return {
        "sel_left":  +I_SEL,
        "sel_right": -I_SEL,
        "drv_left":  I_drive,
        "drv_right": I_drive,
    }


def compute_B_total(point, data, site_ids, currents):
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


def estimate_ffl_x_from_Bx(z_ref, data, site_ids, currents,
                           x_min=X_MIN, x_max=X_MAX, num_samples=N_FFL_SAMPLES):
    xs = np.linspace(x_min, x_max, num_samples)
    best_x = 0.0
    best_val = None

    for x in xs:
        point = np.array([x, 0.0, z_ref])
        B = compute_B_total(point, data, site_ids, currents)
        Bx = B[0]
        val = abs(Bx)
        if best_val is None or val < best_val:
            best_val = val
            best_x = x

    return best_x, best_val


def compute_force_to_ffl(sphere_pos, x_ffl):
    x = sphere_pos[0]

    Fx = K_POS * (x_ffl - x)
    Fy = 0.0
    Fz = 0.0
    F = np.array([Fx, Fy, Fz], dtype=float)

    norm = np.linalg.norm(F)
    if norm > F_MAX:
        F *= F_MAX / (norm + 1e-12)

    return F


_prev_contacts = set()

def log_new_collisions(model, data):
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


def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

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

            sphere_pos = data.xpos[sphere_body_id].copy()

            currents = compute_currents(t_sim)

            z_ref = sphere_pos[2]
            x_ffl, Bx_min = estimate_ffl_x_from_Bx(z_ref, data, site_ids, currents)

            F = compute_force_to_ffl(sphere_pos, x_ffl)

            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[sphere_body_id, 0:3] = F

            mujoco.mj_step(model, data)

            log_new_collisions(model, data)

            if int(t_sim) != int(last_print_t):
                last_print_t = t_sim
                print(f"t={t_sim:5.2f}  x_ffl={x_ffl:+.3f}  min|Bx|={Bx_min:.3e}  F={F}")

            viewer.sync()

            dt = model.opt.timestep
            to_sleep = dt - (time.time() - step_start)
            if to_sleep > 0:
                time.sleep(to_sleep)

            if time.time() - start_walltime > 450.0:
                break


if __name__ == "__main__":
    main()
