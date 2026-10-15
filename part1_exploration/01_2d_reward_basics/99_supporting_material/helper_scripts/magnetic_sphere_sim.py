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


def compute_force_from_grad_B2(pos, coils, k_grad=5e5, h=0.01):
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
    p.setGravity(0, 0, 0)          # no gravity -> ball stays at same height
    p.setTimeStep(1.0 / 240.0)

    # Plane just for visual background
    plane_id = p.loadURDF("plane.urdf")

    # ---------- ONE LEFT WALL ----------
    wall_half_extents = [0.01, 0.6, 0.4]  # thin in x, wide in y, some height in z
    col_wall = p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half_extents)
    vis_wall = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=wall_half_extents,
        rgbaColor=[0.8, 0.8, 0.8, 1.0]
    )

    # Left wall at x = -0.6
    left_wall_id = p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=col_wall,
        baseVisualShapeIndex=vis_wall,
        basePosition=[-0.6, 0.0, wall_half_extents[2]]
    )
    # High restitution so it reflects, very little friction
    p.changeDynamics(left_wall_id, -1,
                     restitution=0.9,
                     lateralFriction=0.02)

    # ---------- SPHERE ----------
    sphere_radius = 0.05   # 5 cm
    mass = 0.2

    col_sphere = p.createCollisionShape(p.GEOM_SPHERE, radius=sphere_radius)
    vis_sphere = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=sphere_radius,
        rgbaColor=[1, 0, 0, 1]  # red
    )

    # Fixed height for 2D-like motion
    z_plane = 0.2
    sphere_start_pos = [0.3, 0.0, z_plane]   # starts on the right
    sphere_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_sphere,
        baseVisualShapeIndex=vis_sphere,
        basePosition=sphere_start_pos
    )

    # Very low damping & friction => natural sliding & bouncing
    p.changeDynamics(
        sphere_id,
        -1,
        linearDamping=0.0,
        angularDamping=0.0,
        restitution=0.9,
        lateralFriction=0.02,
        spinningFriction=0.0,
        rollingFriction=0.0
    )

    # Give the ball an initial velocity toward the wall
    initial_velocity = [-1.5, 0.2, 0.0]  # towards -x, slight +y
    p.resetBaseVelocity(sphere_id, linearVelocity=initial_velocity)

    # ---------- COIL NEAR THE WALL ----------
    # Coil at same height as ball, slightly in front of wall
    coils = [
        {
            "name": "coil_near_wall",
            "center": [-0.5, 0.0, z_plane],  # between ball and wall
            "radius": 0.08,                  # 8 cm radius
            "current": 10.0,                 # 10 A effective
            "color": [0, 0.5, 1, 1],
            "n_segments": 200
        }
    ]

    # Draw coil as blue circle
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

    print("Scenario:")
    print(" - No gravity: ball moves in a horizontal plane.")
    print(" - Left grey wall at x = -0.6, high restitution (bouncy).")
    print(" - Blue circle = coil near the wall (Biot–Savart).")
    print(" - Red ball starts on the right with an initial velocity towards the wall.")
    print("Ball should head toward the wall, hit it, reflect, while the coil slightly pulls it toward itself.")

    step = 0

    # ---------- Simulation loop ----------
    try:
        while True:
            pos, orn = p.getBasePositionAndOrientation(sphere_id)

            # Compute magnetic force from grad |B|^2
            F = compute_force_from_grad_B2(
                pos,
                coils,
                k_grad=5e5,   # main knob: change for stronger/weaker magnetic effect
                h=0.01
            )
            # Keep motion in the plane: ignore z-force
            F[2] = 0.0

            if step % 240 == 0:
                print(f"t={step/240:.1f}s, pos=({pos[0]:.3f},{pos[1]:.3f}), |F|={np.linalg.norm(F):.2e} N")

            p.applyExternalForce(
                objectUniqueId=sphere_id,
                linkIndex=-1,
                forceObj=F.tolist(),
                posObj=pos,
                flags=p.WORLD_FRAME
            )

            # Optional: limit speed so the ball stays in view
            lin_vel, ang_vel = p.getBaseVelocity(sphere_id)
            lin_vel = np.array(lin_vel)
            speed = np.linalg.norm(lin_vel)
            v_max = 5.0
            if speed > v_max and speed > 1e-6:
                lin_vel = lin_vel * (v_max / speed)
                p.resetBaseVelocity(sphere_id, lin_vel.tolist(), ang_vel)

            p.stepSimulation()
            step += 1
            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:
        print("Simulation stopped.")

    p.disconnect()


if __name__ == "__main__":
    main()
