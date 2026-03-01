"""
Test IK v2: Uses mj_forward only (no mj_step during IK) to avoid physics
instabilities. Tests reachability at various heights to find usable workspace.
"""

import numpy as np
import mujoco
import os

SCENE_XML = os.path.join(
    os.path.dirname(__file__),
    "lekiwi/packages/lekiwi_sim/lekiwi_sim/assets/scene.xml",
)

ARM_QPOS_INDICES = list(range(10, 16))
ARM_DOF_SLICE = slice(9, 15)
ARM_CTRL_INDICES = list(range(3, 9))
HOME_QPOS = np.array([0, 0, 0, 1.57, -1.57, 0], dtype=float)

JOINT_LIMITS_LOW = np.array([-1.92, -1.747, -1.657, -1.66, -2.79, 0.0])
JOINT_LIMITS_HIGH = np.array([1.92, 1.747, 1.657, 1.66, 2.79, 0.6])


def load_model():
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    return model, data


def reset_to_home(model, data):
    mujoco.mj_resetData(model, data)
    for i, idx in enumerate(ARM_QPOS_INDICES):
        data.qpos[idx] = HOME_QPOS[i]
    for i, idx in enumerate(ARM_CTRL_INDICES):
        data.ctrl[idx] = HOME_QPOS[i]
    mujoco.mj_forward(model, data)


def get_arm_qpos(data):
    return np.array([data.qpos[i] for i in ARM_QPOS_INDICES])


def set_arm_qpos(data, qpos):
    for i, idx in enumerate(ARM_QPOS_INDICES):
        data.qpos[idx] = qpos[i]


def kinematic_ik(model, data, target_pos, max_iters=500, step_size=1.0,
                 tol=0.002, damping=1e-3, body_name="Fixed_Jaw"):
    """
    Kinematic IK - uses mj_forward only (no mj_step), so the robot base
    doesn't move/tip. This is pure kinematic solving.
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    nv = model.nv

    for iteration in range(max_iters):
        mujoco.mj_forward(model, data)

        ee_pos = data.xpos[body_id].copy()
        error = target_pos - ee_pos
        error_norm = np.linalg.norm(error)

        if error_norm < tol:
            return ee_pos, error_norm, True

        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        mujoco.mj_jacBody(model, data, jacp, jacr, body_id)

        # Use only the 5 arm joints (not jaw) for position IK
        J = jacp[:, 9:14]  # 3x5 (exclude jaw DOF at index 14)

        # Damped least squares
        JJT = J @ J.T + damping * np.eye(3)
        dq = J.T @ np.linalg.solve(JJT, error) * step_size

        arm_q = get_arm_qpos(data)
        arm_q[:5] += dq  # Only update first 5 joints (not jaw)

        # Clamp
        arm_q = np.clip(arm_q, JOINT_LIMITS_LOW, JOINT_LIMITS_HIGH)

        set_arm_qpos(data, arm_q)

    mujoco.mj_forward(model, data)
    ee_pos = data.xpos[body_id].copy()
    error_norm = np.linalg.norm(target_pos - ee_pos)
    return ee_pos, error_norm, error_norm < 0.01


def main():
    print("=" * 70)
    print("LeKiwi SO-100 Arm IK Test v2 (Kinematic Only)")
    print("=" * 70)

    model, data = load_model()

    # ── 1. Settle to find cube positions ──
    reset_to_home(model, data)
    for _ in range(500):
        mujoco.mj_step(model, data)

    cube_names = ["blue_cube", "red_cube", "green_cube"]
    cube_z_values = []
    for cname in cube_names:
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cname)
        pos = data.xpos[cid].copy()
        cube_z_values.append(pos[2])
        print(f"  {cname}: {pos}")

    avg_cube_z = np.mean(cube_z_values)
    print(f"\n  Average cube z: {avg_cube_z:.4f}")

    # ── 2. Find the robot base height after settling ──
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Base")
    base_pos = data.xpos[base_id].copy()
    print(f"  Arm base body position: {base_pos}")

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Fixed_Jaw")
    ee_pos = data.xpos[ee_id].copy()
    print(f"  End-effector position (home, after settling): {ee_pos}")

    # ── 3. Now do IK tests with kinematic approach ──
    # First, lock the base by resetting and using mj_forward only
    print("\n" + "=" * 70)
    print("Kinematic IK Tests (base locked)")
    print("=" * 70)

    reset_to_home(model, data)
    mujoco.mj_forward(model, data)

    base_pos_kin = data.xpos[base_id].copy()
    ee_pos_kin = data.xpos[ee_id].copy()
    print(f"  Arm base (kinematic): {base_pos_kin}")
    print(f"  EE home (kinematic): {ee_pos_kin}")

    # Test various z-heights
    print("\n  --- Z-height reachability scan (x=0.25, y=0) ---")
    for z in np.arange(-0.15, 0.30, 0.01):
        reset_to_home(model, data)
        mujoco.mj_forward(model, data)
        target = np.array([0.25, 0.0, z])
        _, err, success = kinematic_ik(model, data, target)
        status = "REACH" if success else "     "
        print(f"    z={z:+.3f}: err={err:.4f} [{status}]")

    # ── 4. Specific target tests ──
    print("\n  --- Specific target tests ---")
    targets = [
        ("Red cube (settled)", np.array([0.30, 0.0, avg_cube_z])),
        ("Red cube +30mm", np.array([0.30, 0.0, avg_cube_z + 0.03])),
        ("Red cube +50mm", np.array([0.30, 0.0, avg_cube_z + 0.05])),
        ("x=0.20 at cube z", np.array([0.20, 0.0, avg_cube_z])),
        ("x=0.20 +50mm", np.array([0.20, 0.0, avg_cube_z + 0.05])),
        ("x=0.15 at cube z", np.array([0.15, 0.0, avg_cube_z])),
        ("x=0.15 +50mm", np.array([0.15, 0.0, avg_cube_z + 0.05])),
        ("Home EE pos", ee_pos_kin.copy()),
        ("Front center low", np.array([0.20, 0.0, -0.05])),
        ("Front center z=0", np.array([0.20, 0.0, 0.0])),
        ("Front center z=0.05", np.array([0.20, 0.0, 0.05])),
        ("Front center z=0.10", np.array([0.20, 0.0, 0.10])),
    ]

    for name, target in targets:
        reset_to_home(model, data)
        mujoco.mj_forward(model, data)
        final_pos, err, success = kinematic_ik(model, data, target)
        status = "OK" if success else "FAIL"
        arm_q = get_arm_qpos(data)
        print(f"    [{status}] {name:25s}: target={target}, reached={final_pos}, err={err:.4f}")
        if success:
            print(f"          joints: {arm_q}")

    # ── 5. Workspace mapping at several z-heights ──
    print("\n" + "=" * 70)
    print("Workspace Mapping")
    print("=" * 70)

    x_range = np.arange(0.05, 0.40, 0.02)
    y_range = np.arange(-0.25, 0.26, 0.02)

    # Test at multiple z heights
    z_levels = [-0.10, -0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]

    workspace_data = {}
    for z in z_levels:
        reach_count = 0
        total = 0
        reachable_xy = []
        for x in x_range:
            for y in y_range:
                total += 1
                target = np.array([x, y, z])
                reset_to_home(model, data)
                mujoco.mj_forward(model, data)
                _, err, success = kinematic_ik(model, data, target, max_iters=300, tol=0.008)
                if success:
                    reach_count += 1
                    reachable_xy.append((x, y))

        workspace_data[z] = (reach_count, total, reachable_xy)
        pct = 100 * reach_count / total if total > 0 else 0
        print(f"  z={z:+.3f}: {reach_count}/{total} reachable ({pct:.1f}%)")

        if reachable_xy:
            xs = [p[0] for p in reachable_xy]
            ys = [p[1] for p in reachable_xy]
            print(f"           x=[{min(xs):.2f}, {max(xs):.2f}], y=[{min(ys):.2f}, {max(ys):.2f}]")

    # ── 6. Can we reach cube z by tilting the robot approach? ──
    # Test with different initial arm poses
    print("\n" + "=" * 70)
    print("Testing IK from different starting poses")
    print("=" * 70)

    alt_starts = [
        ("home", HOME_QPOS.copy()),
        ("rest", np.array([0, -1.75, 1.59, 1.13, 0, 0], dtype=float)),
        ("reaching_down", np.array([0, 1.0, -1.0, 1.57, -1.57, 0], dtype=float)),
        ("reaching_fwd", np.array([0, 0.5, -0.5, 1.0, -1.57, 0], dtype=float)),
    ]

    test_pos = np.array([0.25, 0.0, avg_cube_z])
    for name, start_q in alt_starts:
        reset_to_home(model, data)
        set_arm_qpos(data, start_q)
        mujoco.mj_forward(model, data)

        start_ee = data.xpos[ee_id].copy()
        final_pos, err, success = kinematic_ik(model, data, test_pos, max_iters=500)
        status = "OK" if success else "FAIL"
        final_q = get_arm_qpos(data)
        print(f"  [{status}] start={name:15s}: start_ee={start_ee}, err={err:.4f}")
        if err < 0.05:
            print(f"          final_ee={final_pos}, joints={final_q}")

    # ── 7. What is the lowest z we can reach? ──
    print("\n" + "=" * 70)
    print("Minimum reachable z at various x positions")
    print("=" * 70)

    for x in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        min_z = None
        for z in np.arange(-0.12, 0.20, 0.005):
            reset_to_home(model, data)
            mujoco.mj_forward(model, data)
            target = np.array([x, 0.0, z])
            _, err, success = kinematic_ik(model, data, target, max_iters=300, tol=0.008)
            if success:
                min_z = z
                break
        if min_z is not None:
            print(f"  x={x:.2f}: min reachable z = {min_z:+.3f}")
        else:
            print(f"  x={x:.2f}: cannot reach y=0 at any tested z")

    # ── 8. Final Summary ──
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"  Floor geom z: -0.1 (in scene XML)")
    print(f"  Cube initial pos z: 0.08 (in scene XML)")
    print(f"  Cube settled z (center): {avg_cube_z:.4f}")
    print(f"  Cube half-size: 0.016m (cube top at z={avg_cube_z + 0.016:.4f})")
    print(f"  Arm base z (kinematic): {base_pos_kin[2]:.4f}")
    print(f"  EE home z (kinematic): {ee_pos_kin[2]:.4f}")
    print(f"  Ground plane z: -0.10")
    print()
    print("  The robot base sits above the ground on wheels.")
    print("  The arm is mounted on top of the robot base.")
    print("  Key question: Can the EE reach down to cube level?")


if __name__ == "__main__":
    main()
