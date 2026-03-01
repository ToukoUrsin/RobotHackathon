"""Test 5000-step ACT with n_action_steps=1 (re-query every step)."""
import numpy as np
import mujoco
import torch
import safetensors.torch as st
from lerobot.policies.act.modeling_act import ACTPolicy

SCENE_XML = '/root/scene_datacollect.xml'
HOME_ARM = np.array([0.0, 0.0, 0.0, 1.57, -1.57, 0.0])
ARM_JOINT_NAMES = ['Rotation', 'Pitch', 'Elbow', 'Wrist_Pitch', 'Wrist_Roll', 'Jaw']
ARM_QPOS_START = 10
ARM_DOF_START = 9
IDX_ARM_START = 3
CUBE_NAMES = ['red_cube', 'blue_cube', 'green_cube']
CUBE_COLORS = {'red_cube': 'red', 'blue_cube': 'blue', 'green_cube': 'green'}
CUBE_ON_TABLE_Z = 0.016

CKPT = '/root/outputs/act_lekiwi/checkpoints/005000/pretrained_model'
policy = ACTPolicy.from_pretrained(CKPT)

# KEY FIX: re-query the model every step instead of running open-loop
policy.config.n_action_steps = 1
print(f"Set n_action_steps={policy.config.n_action_steps} (was 100)")

policy = policy.to('cuda').eval()

pre = st.load_file(CKPT + '/policy_preprocessor_step_3_normalizer_processor.safetensors')
img_mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1).cuda()
img_std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1).cuda()
state_mean = pre['observation.state.mean'].cuda()
state_std = pre['observation.state.std'].cuda()
action_mean = pre['action.mean'].cuda()
action_std = pre['action.std'].cuda()

model = mujoco.MjModel.from_xml_path(SCENE_XML)
data = mujoco.MjData(model)
top_r = mujoco.Renderer(model, height=480, width=640)
wrist_r = mujoco.Renderer(model, height=480, width=640)
ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'Fixed_Jaw')

rng = np.random.default_rng(77)

for ep in range(5):
    cube_name = CUBE_NAMES[ep % 3]
    color = CUBE_COLORS[cube_name]

    mujoco.mj_resetData(model, data)
    data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = HOME_ARM.copy()
    data.ctrl[IDX_ARM_START:IDX_ARM_START + 6] = HOME_ARM.copy()

    cx = rng.uniform(0.15, 0.27)
    cy = rng.uniform(-0.09, 0.09)
    cube_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_name)
    cube_jnt = model.body_jntadr[cube_bid]
    cube_qadr = model.jnt_qposadr[cube_jnt]
    data.qpos[cube_qadr:cube_qadr + 3] = [cx, cy, CUBE_ON_TABLE_Z + 0.005]
    data.qpos[cube_qadr + 3:cube_qadr + 7] = [1, 0, 0, 0]

    for name in CUBE_NAMES:
        if name != cube_name:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            qadr = model.jnt_qposadr[model.body_jntadr[bid]]
            data.qpos[qadr:qadr + 3] = [10, 10, 10]

    for _ in range(300):
        data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = HOME_ARM
        data.ctrl[IDX_ARM_START:IDX_ARM_START + 6] = HOME_ARM
        data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0
        mujoco.mj_step(model, data)

    cube_pos = data.xpos[cube_bid].copy()
    print(f"\nEp {ep} [{color}] cube=({cube_pos[0]:.3f},{cube_pos[1]:.3f},{cube_pos[2]:.3f})")

    policy.reset()
    min_ee_z = 999.0
    min_dist = 999.0
    gripper_at_lowest = 0.0

    for step in range(85):
        top_r.update_scene(data, camera='top')
        top_img = top_r.render().copy()
        wrist_r.update_scene(data, camera='wrist')
        wrist_img = wrist_r.render().copy()

        arm_state = np.zeros(6, dtype=np.float32)
        for i, name in enumerate(ARM_JOINT_NAMES):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                arm_state[i] = data.qpos[model.jnt_qposadr[jid]]

        top_t = (torch.from_numpy(top_img).float().permute(2, 0, 1).cuda() / 255.0 - img_mean) / img_std
        wrist_t = (torch.from_numpy(wrist_img).float().permute(2, 0, 1).cuda() / 255.0 - img_mean) / img_std
        state_t = (torch.from_numpy(arm_state).float().cuda() - state_mean) / (state_std + 1e-8)

        batch = {
            'observation.images.top': top_t.unsqueeze(0),
            'observation.images.wrist': wrist_t.unsqueeze(0),
            'observation.state': state_t.unsqueeze(0),
        }
        with torch.no_grad():
            action_norm = policy.select_action(batch)
        action = (action_norm.squeeze(0) * (action_std + 1e-8) + action_mean).cpu().numpy()

        for i in range(6):
            lo, hi = model.actuator_ctrlrange[IDX_ARM_START + i]
            action[i] = np.clip(action[i], lo, hi)
        data.qpos[ARM_QPOS_START:ARM_QPOS_START + 6] = action
        data.qvel[ARM_DOF_START:ARM_DOF_START + 6] = 0
        mujoco.mj_forward(model, data)

        ee_pos = data.xpos[ee_id]
        dist = np.linalg.norm(ee_pos - data.xpos[cube_bid])
        if ee_pos[2] < min_ee_z:
            min_ee_z = float(ee_pos[2])
            gripper_at_lowest = float(action[5])
        if dist < min_dist:
            min_dist = float(dist)

        if step % 10 == 0:
            print(f"  s{step:2d}: act=[{action[0]:+.3f},{action[1]:+.3f},{action[2]:+.3f},"
                  f"{action[3]:+.3f},{action[4]:+.3f},{action[5]:+.3f}] "
                  f"ee=({ee_pos[0]:.3f},{ee_pos[1]:.3f},{ee_pos[2]:.3f}) cube_z={data.xpos[cube_bid][2]:.3f}")

    final_z = data.xpos[cube_bid][2]
    lifted = final_z > cube_pos[2] + 0.02
    tag = "LIFTED" if lifted else "NOT LIFTED"
    print(f"  => min_ee_z={min_ee_z:.3f} min_dist={min_dist:.3f} "
          f"gripper@lowest={gripper_at_lowest:.2f} "
          f"cube_z={cube_pos[2]:.3f}->{final_z:.3f} {tag}")
