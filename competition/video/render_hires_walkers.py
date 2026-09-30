"""Native 1920x1080 re-render of the L-track walker clips (kinematic replay of
the logged trajectories, same method and frame stride as
scripts/l4_render_traj_mujoco.py, so frame i here == frame i of the archive
GIF). Adds a slow camera orbit. Frames are written as JPEGs so the compositor
can stream them without holding GBs in RAM. Run from the repo root."""
import os, sys
sys.path.insert(0, "src")
import numpy as np
import mujoco
from PIL import Image
from nmc.platform.go2_rl_walker import _load_model

W, H = 1920, 1080
OUT = os.path.join("competition", "video", "tmp", "hires")
JOBS = [("dagger_v3", "data/l4_dagger_v3_walktest.npz"),
        ("sparse_t5_v3", "data/l4_sparse_t5_v3_walktest.npz"),
        ("crouch", "data/l4_walk_traj.npz")]


def render(tag, traj, max_steps=500, stride=2):
    d = np.load(traj, allow_pickle=True)
    base_pos, base_quat, joint_pos = d["base_pos"], d["base_quat"], d["joint_pos"]
    isaac = [str(x) for x in d["joint_names"]]
    model = _load_model()
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    act = [n for n in names if n and n != "floating_base" and "_joint" in n]
    remap = [isaac.index(n) for n in act]
    data = mujoco.MjData(model)
    base_id = model.body("base").id
    r = mujoco.Renderer(model, height=H, width=W)
    out = os.path.join(OUT, tag)
    os.makedirs(out, exist_ok=True)
    n = min(max_steps, base_pos.shape[0])
    cam = mujoco.MjvCamera()   # persistent: the tracking camera smooths toward the body
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = base_id
    cam.distance, cam.elevation = 1.35, -19
    cam.lookat[:] = base_pos[0]
    k = 0
    for t in range(0, n, stride):
        data.qpos[0:3] = base_pos[t]
        data.qpos[3:7] = base_quat[t]
        data.qpos[7:19] = joint_pos[t][remap]
        mujoco.mj_forward(model, data)
        cam.azimuth = 118 + 0.07 * t
        r.update_scene(data, camera=cam)
        Image.fromarray(r.render()).save(os.path.join(out, f"{k:04d}.jpg"), quality=92)
        k += 1
    r.close()
    print(f"{tag}: {k} frames -> {out}", flush=True)


for tag, traj in JOBS:
    render(tag, traj)
