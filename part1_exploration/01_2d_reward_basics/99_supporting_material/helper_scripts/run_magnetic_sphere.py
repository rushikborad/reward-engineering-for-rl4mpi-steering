import time
from dataclasses import dataclass

import numpy as np
import mujoco
import mujoco.viewer

MU0 = 4e-7 * np.pi  # magnetic constant (H/m)
XML_PATH = str(__import__("pathlib").Path(__file__).resolve().parent / "../xml_models/magnetic_corridor.xml")

# ---------------- Biot–Savart for circular coil ---------------- #

def circular_coil_B(point, center, axis, radius, current, n_segments=200):
    """
    B field at 'point' from a circular coil using Biot–Savart:
    dB = mu0 I / (4π) * (dl × r_vec) / |r_vec|^3
    """
    point = np.asarray(point, dtype=float)
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)

    # Build orthonormal basis (e1,e2) in coil plane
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


# ---------------- Magnetic material model --------------------- #

@dataclass
class MagneticMaterial:
    """
    Simple "magnetic material" model for the sphere.
    """
    enabled: bool = True
    kind: str = "superparamagnetic"   # "paramagnetic", "diamagnetic", "ferromagnetic", "superparamagnetic"
    chi: float = 1.0             # linear susceptibility (para/dia)
    Ms: float = 1.0              # saturation magnetisation (ferro/super)
    B_sat: float = 0.1           # saturation field scale


def material_factor(B_mag: float, mat: MagneticMaterial) -> float:
    """
    Dimensionless factor depending on |B| and material type.
    This scales the magnetic force.
    """
    if not mat.enabled:
        return 0.0

    eps = 1e-9

    if mat.kind == "paramagnetic":
        return mat.chi

    if mat.kind == "diamagnetic":
        return -abs(mat.chi)

    if mat.kind in ("ferromagnetic", "superparamagnetic"):
        x = B_mag / (mat.B_sat + eps)
        return mat.Ms * np.tanh(x) / (B_mag + eps)

    return mat.chi


# ---------------- Selective magnetic force --------------------- #

# Make these moderate; we’ll also clip the final force
K_FORCE      = 50.0     # global scale
COIL_CURRENT = 80.0     # A
COIL_RADIUS  = 0.5     # m

# Force safety limits
MIN_DIST = 0.03   # below this distance to coil, ignore force (avoid singularity)
F_MAX    = 5.0    # maximum allowed |F| (Newtons)

# Spatial "magnetic zone": only between these y-limits
Y_ZONE_MIN = 0.0
Y_ZONE_MAX = 0.7


def magnetic_force_on_sphere(point, coil_center, coil_axis,
                             material: MagneticMaterial,
                             magnet_on: bool = True):
    """
    Single coil in front of the ball.

    - Only acts when magnet_on is True
    - Only acts if sphere.y is in [Y_ZONE_MIN, Y_ZONE_MAX]
    - Force is restricted to the horizontal plane (no vertical component)
    - Force magnitude is clipped to F_MAX
    """
    if not magnet_on or not material.enabled:
        return np.zeros(3, dtype=float)

    # Region-based selectivity
    y = point[1]
    if y < Y_ZONE_MIN or y > Y_ZONE_MAX:
        return np.zeros(3, dtype=float)

    # Biot–Savart field
    B = circular_coil_B(
        point=point,
        center=coil_center,
        axis=coil_axis,
        radius=COIL_RADIUS,
        current=COIL_CURRENT,
    )
    B_mag = np.linalg.norm(B)
    if B_mag < 1e-12:
        return np.zeros(3, dtype=float)

    # Material-dependent factor
    m_factor = material_factor(B_mag, material)
    if abs(m_factor) < 1e-12:
        return np.zeros(3, dtype=float)

    # Direction: only in the horizontal plane (ignore vertical)
    direction = coil_center - point
    direction[2] = 0.0  # no Z component → stays on the ground
    dist = np.linalg.norm(direction)
    if dist < MIN_DIST:
        # Too close to coil center -> avoid huge forces
        return np.zeros(3, dtype=float)
    direction /= dist

    # Raw force
    F = K_FORCE * m_factor * B_mag * direction

    # Clip magnitude for safety
    F_norm = np.linalg.norm(F)
    if F_norm > F_MAX:
        F *= F_MAX / F_norm

    return F


# ---------------- Collision helpers --------------------------- #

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


def collided_with_front_wall(data, sphere_geom_id, front_geom_id):
    """
    Returns True in a step where sphere is touching the front wall.
    """
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = c.geom1, c.geom2
        if ((g1 == sphere_geom_id and g2 == front_geom_id) or
            (g2 == sphere_geom_id and g1 == front_geom_id)):
            return True
    return False


# ---------------- Main simulation loop ------------------------ #

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # IDs
    sphere_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sphere")
    coil_site_id   = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "coil_front_center")
    sphere_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sphere_geom")
    front_geom_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wall_front_geom")

    # Choose magnetic properties here
    sphere_material = MagneticMaterial(
        enabled=True,
        kind="diamagnetic",  # try "paramagnetic", "diamagnetic", "superparamagnetic"
        chi=0.5,
        Ms=2.0,
        B_sat=0.1,
    )

    magnet_on = True  # event-based selectivity flag

    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_walltime = time.time()
        while viewer.is_running():
            step_start = time.time()

            # Sphere position
            sphere_pos = data.xpos[sphere_body_id].copy()

            # Coil centre + axis
            coil_center = data.site_xpos[coil_site_id].copy()
            coil_rot = data.site_xmat[coil_site_id].reshape(3, 3)
            coil_axis = coil_rot[:, 2]

            # Selective magnetic force with material properties
            F = magnetic_force_on_sphere(
                sphere_pos, coil_center, coil_axis, sphere_material, magnet_on
            )

            # Apply to sphere
            data.xfrc_applied[:] = 0.0
            data.xfrc_applied[sphere_body_id, 0:3] = F

            # Step physics
            mujoco.mj_step(model, data)

            # Log all new collisions
            log_new_collisions(model, data)

            # Turn magnet off after first hit on front wall
            if magnet_on and collided_with_front_wall(data, sphere_geom_id, front_geom_id):
                print("Sphere hit front wall -> turning magnet OFF.")
                magnet_on = True

            # Update viewer
            viewer.sync()

            # Keep roughly real time
            dt = model.opt.timestep
            to_sleep = dt - (time.time() - step_start)
            if to_sleep > 0:
                time.sleep(to_sleep)

            # Stop after 60 s
            if time.time() - start_walltime > 60.0:
                break


if __name__ == "__main__":
    main()
