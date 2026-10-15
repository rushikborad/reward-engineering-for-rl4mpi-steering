import pybullet as p
import pybullet_data
import numpy as np
import time
import math

# Vacuum permeability
MU_0 = 4 * math.pi * 1e-7


# ---------- Biot–Savart for a circular current loop ----------

def biot_savart_loop(point, center, radius, current, n_segments=200):
    """
    Magnetic field B at 'point' due to a circular current loop.

    Loop lies in XY-plane (normal +Z), centered at 'center' = [cx, cy, cz].
    radius in meters, current in Amperes.

    Discrete Biot–Savart:
        dB = mu0 * I / (4*pi) * (dl x r_vec) / |r_vec|^3
    """
    point = np.array(point, dtype=float)
    center = np.array(center, dtype=float)

    B = np.zeros(3, dtype=float)

    for i in range(n_segments):
        phi1 = 2 * math.pi * i / n_segments
        phi2 = 2 * math.pi * (i + 1) / n_segments

        p1 = center + np.array([
            radius * math.cos(phi1),
            radius * math.sin(phi1),
            0.0
        ])
        p2 = center + np.array([
            radius * math.cos(phi2),
            radius * math.sin(phi2),
            0.0
        ])

        dl = p2 - p1
        r_vec = point - p1
        r_norm = np.linalg.norm(r_vec)
        if r_norm < 1e-6:
            continue

        dB = MU_0 * current / (4 * math.pi) * np.cross(dl, r_vec) / (r_norm**3 + 1e-12)
        B += dB

    return B


def compute_total_B(point, coils):
    """Sum B-field from all coils at a given point."""
    B_total = np.zeros(3, dtype=float)
    for coil in coils:
        B_total += biot_savart_loop(
            point=point,
            center=np.array(coil["center"], dtype=float),
            radius=coil["radius"],
            current=coil["current"],
            n_segments=coil.get("n_segments", 200),
        )
    return B_total


def compute_force_from_grad_B2(pos, coils, k_grad=3e6, h=0.01):
    """
    Force on a small paramagnetic sphere:
        F ≈ k_grad * ∇|B|^2

    k_grad is scaled so motion is clearly visible.
    """
    pos = np.array(pos, dtype=float)
    grad = np.zeros(3, dtype=float)

    for i in range(3):
        e = np.zeros(3, dtype=float)
        e[i] = 1.0

        B_plus = compute_total_B(pos + h * e, coils)
        B_minus = compute_total_B(pos - h * e, coils)

        B2_plus = np.dot(B_plus, B_plus)
        B2_minus = np.dot(B_minus, B_minus)

        grad[i] = (B2_plus - B2_minus) / (2.0 * h)

    F = k_grad * grad
    return F


# ---------- Main PyBullet simulation ----------

def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())

    p.resetSimulation()
    p.setGravity(0, 0, 0)          # no gravity -> ball moves in a horizontal plane
    dt = 1.0 / 240.0
    p.setTimeStep(dt)

    # Plane just for visual background
    plane_id = p.loadURDF("plane.urdf")

    # ---------- ONE LEFT WALL ----------
    wall_half_extents = [0.01, 0.7, 0.4]  # thin in x, wide in y, some height in z
    col_wall = p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half_extents)
    vis_wall = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=wall_half_extents,
        rgbaColor=[0.8, 0.8, 0.8, 1.0]
    )

    x_wall = -0.6
    left_wall_id = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=col_wall,
        baseVisualShapeIndex=vis_wall,
        basePosition=[x_wall, 0.0, wall_half_extents[2]]
    )
    # Moderate bounce, some friction so it feels “natural”
    p.changeDynamics(left_wall_id, -1,
                     restitution=0.5,
                     lateralFriction=0.1)

    # ---------- SPHERE ----------
    sphere_radius = 0.05   # 5 cm
    mass = 0.1

    col_sphere = p.createCollisionShape(p.GEOM_SPHERE, radius=sphere_radius)
    vis_sphere = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=sphere_radius,
        rgbaColor=[1, 0, 0, 1]  # red
    )

    z_plane = 0.2  # fixed height for “2D” motion
    start_pos = [0.35, 0.0, z_plane]
    sphere_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_sphere,
        baseVisualShapeIndex=vis_sphere,
        basePosition=start_pos
    )

    # Some damping + friction so energy slowly decays
    p.changeDynamics(
        sphere_id,
        -1,
        linearDamping=0.02,
        angularDamping=0.02,
        restitution=0.5,
        lateralFriction=0.1,
        spinningFriction=0.0,
        rollingFriction=0.0
    )

    # Initial “throw” roughly toward the wall
    initial_velocity = [-1.0, 0.2, 0.0]
    p.resetBaseVelocity(sphere_id, linearVelocity=initial_velocity)

    # ---------- COILS ----------
    # X-axis pairs (as before)
    coil_spacing_x = 0.4          # distance from center to each coil in x
    R_pair_x = 0.10               # radius of x coils
    I_grad_x = 10.0               # gradient (selection) current along x
    I_drive_amp = 6.0             # amplitude of drive (uniform) current along x
    drive_freq = 0.25             # Hz, how fast FFL moves

    # NEW: Y-axis gradient pair (orthogonal)
    coil_spacing_y = 0.3
    R_pair_y = 0.10
    I_grad_y = 10.0               # gradient current along y

    coils = [
        # --- X gradient pair (anti-Helmholtz) ---
        {
            "name": "grad_x_left",
            "center": [-coil_spacing_x, 0.0, z_plane],
            "radius": R_pair_x,
            "current": +I_grad_x,
            "color": [0, 0, 1, 1],  # blue
            "n_segments": 200
        },
        {
            "name": "grad_x_right",
            "center": [coil_spacing_x, 0.0, z_plane],
            "radius": R_pair_x,
            "current": -I_grad_x,
            "color": [0, 0, 1, 1],
            "n_segments": 200
        },

        # --- X drive pair (Helmholtz, dynamic) ---
        {
            "name": "drive_x_left",
            "center": [-coil_spacing_x, 0.0, z_plane],
            "radius": R_pair_x,
            "current": 0.0,          # will be updated each step
            "color": [0, 1, 0, 1],   # green
            "n_segments": 200
        },
        {
            "name": "drive_x_right",
            "center": [coil_spacing_x, 0.0, z_plane],
            "radius": R_pair_x,
            "current": 0.0,          # will be updated each step
            "color": [0, 1, 0, 1],
            "n_segments": 200
        },

        # --- Y gradient pair (anti-Helmholtz, orthogonal) ---
        {
            "name": "grad_y_bottom",
            "center": [0.0, -coil_spacing_y, z_plane],
            "radius": R_pair_y,
            "current": +I_grad_y,
            "color": [1, 0, 1, 1],   # magenta
            "n_segments": 200
        },
        {
            "name": "grad_y_top",
            "center": [0.0, coil_spacing_y, z_plane],
            "radius": R_pair_y,
            "current": -I_grad_y,
            "color": [1, 0, 1, 1],
            "n_segments": 200
        },
    ]

    # Draw all coils as debug circles
    for coil in coils:
        center = np.array(coil["center"], dtype=float)
        R = coil["radius"]
        segments = 64
        prev_point = None
        for i in range(segments + 1):
            phi = 2 * math.pi * i / segments
            pt = center + np.array([
                R * math.cos(phi),
                R * math.sin(phi),
                0.0
            ])
            if prev_point is not None:
                p.addUserDebugLine(
                    prev_point.tolist(),
                    pt.tolist(),
                    lineColorRGB=coil["color"][:3],
                    lineWidth=2.0,
                    lifeTime=0
                )
            prev_point = pt

    print("Scene:")
    print(" - Left wall at x =", x_wall)
    print(" - X-gradient pair (blue) + X-drive pair (green) create moving FFL along y.")
    print(" - Y-gradient pair (magenta, orthogonal) adds second FFL along x.")
    print(" - Intersection of FFL_x and FFL_y is a field-free point (FFP), shown as a small yellow tick.")
    print(" - Red ball moves in plane, bounces on wall, influenced by all coils.")

    step = 0

    # ---------- Simulation loop ----------
    try:
        while True:
            t = step * dt

            # --- 1. Dynamic drive current on X-drive pair ---
            I_drive = I_drive_amp * math.sin(2 * math.pi * drive_freq * t)

            for coil in coils:
                if coil["name"] in ["drive_x_left", "drive_x_right"]:
                    coil["current"] = I_drive

            # --- 2. Field-free line & point visualisation ---
            # Approximate x-position of FFL_x from drive current
            x_ffl = 0.3 * (I_drive / I_drive_amp) if I_drive_amp > 1e-9 else 0.0
            y_min, y_max = -0.6, 0.6

            # Moving FFL_x (yellow vertical line)
            p.addUserDebugLine(
                [x_ffl, y_min, z_plane],
                [x_ffl, y_max, z_plane],
                [1, 1, 0],      # yellow
                lineWidth=2.0,
                lifeTime=dt     # redraw each frame
            )

            # Static FFL_y is along y=0 (due to symmetric Y-gradient pair).
            # Intersection of these two lines -> approximate field-free point (FFP)
            x_ffp = x_ffl
            y_ffp = 0.0
            p.addUserDebugLine(
                [x_ffp, y_ffp, z_plane - 0.02],
                [x_ffp, y_ffp, z_plane + 0.02],
                [1, 1, 0],
                lineWidth=3.0,
                lifeTime=dt
            )

            # --- 3. Magnetic force on the sphere ---
            pos, orn = p.getBasePositionAndOrientation(sphere_id)

            F = compute_force_from_grad_B2(
                pos,
                coils,
                k_grad=3e6,   # adjust to tune magnet strength
                h=0.01
            )
            # Keep motion in horizontal plane: ignore z-force
            F[2] = 0.0

            if step % 240 == 0:
                print(f"t={t:.2f}s, pos=({pos[0]:.3f},{pos[1]:.3f}), |F|={np.linalg.norm(F):.2e} N, I_drive={I_drive:.2f} A")

            p.applyExternalForce(
                objectUniqueId=sphere_id,
                linkIndex=-1,
                forceObj=F.tolist(),
                posObj=pos,
                flags=p.WORLD_FRAME
            )

            # --- 4. Keep speed reasonable so sim stays stable ---
            lin_vel, ang_vel = p.getBaseVelocity(sphere_id)
            lin_vel = np.array(lin_vel)
            speed = np.linalg.norm(lin_vel)
            v_max = 5.0
            if speed > v_max and speed > 1e-6:
                lin_vel = lin_vel * (v_max / speed)
                p.resetBaseVelocity(sphere_id, lin_vel.tolist(), ang_vel)

            p.stepSimulation()
            step += 1
            time.sleep(dt)

    except KeyboardInterrupt:
        print("Simulation stopped.")

    p.disconnect()


if __name__ == "__main__":
    main()
