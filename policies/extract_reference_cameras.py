"""Đọc camera trực tiếp từ sim MuJoCo gốc (Wuji, 3 task hai tay): intrinsics, extrinsics, hướng nhìn; đưa tay về cùng pose với env Isaac rồi render."""
import json, os, sys
os.environ["MUJOCO_GL"] = "egl"; R0 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R0 + "/repos/DexJoCo-X"); sys.path[:0] = ["evaluation", "."]; sys.dont_write_bytecode = True
import imageio.v2 as iio, mujoco, numpy as np
from scipy.spatial.transform import Rotation as R
from runtime import Runtime
OUT = R0 + "/outputs/camera_compare/"; F = np.diag([1., -1, -1]); spec = {}
for t in ("bimanual_microwave_cook", "bimanual_photograph", "bimanual_unlock_ipad"):
    r = Runtime(t, "wuji", 10_000_000, "arm40_v1"); m, d = r.m, r.d; goal = {"right": np.array([-.58, -.27, 1.304]), "left": np.array([-.58, .27, 1.304])}
    for _ in range(120):
        a = np.zeros(80)
        for s, b in (("right", 0), ("left", 40)): T = r.e.tcp(s); a[b:b + 3] = np.clip(goal[s] - T[:3, 3], -.08, .08); a[b + 3:b + 6] = np.clip(R.from_matrix(F @ T[:3, :3].T).as_rotvec(), -.3, .3)
        r.step(a)
    o = r.observation(); mujoco.mj_forward(m, d); S = {}
    for n, k in (("front", "base"), ("wrist_right", "wrist_right"), ("wrist_left", "wrist_left")):
        c = m.camera(r.cameras[n]["camera_name"]).id; fv = float(m.cam_fovy[c]); f = 128 / np.tan(np.radians(fv) / 2); Rc = d.cam_xmat[c].reshape(3, 3) @ F  # ROS: x phải, y xuống, z tới
        e = dict(mujoco_name=m.camera(c).name, width=256, height=256, fovy_deg=fv, fovx_deg=fv, K=[[f, 0, 128], [0, f, 128], [0, 0, 1]], parent=m.body(m.cam_bodyid[c]).name)
        if n == "front": e.update(pos_world_m=d.cam_xpos[c].tolist(), R_world_cam_ros=Rc.tolist(), view_dir_world=Rc[:, 2].tolist())
        else: T = r.e.tcp(n[6:]); Rl = T[:3, :3].T @ Rc; e.update(pos_tcp_m=(T[:3, :3].T @ (d.cam_xpos[c] - T[:3, 3])).tolist(), R_tcp_cam_ros=Rl.tolist(), view_dir_tcp=Rl[:, 2].tolist())
        S[n] = e; iio.imwrite(f"{OUT}ref_{t}_{n}.png", o[k])
    S["tcp_dat_duoc"] = {s: r.e.tcp(s)[:3, 3].round(4).tolist() for s in goal}; spec[t] = S; print("DEBUG", t, S["tcp_dat_duoc"], flush=True)
same = all(np.allclose(np.array(spec[t][n][k], float), np.array(spec["bimanual_microwave_cook"][n][k], float), atol=2e-4) for t in spec for n in ("front", "wrist_right", "wrist_left") for k in spec[t][n] if k not in ("mujoco_name", "parent"))
json.dump(spec, open(OUT + "reference_cameras.json", "w"), indent=1); print("RESULT ref_cam 3 task cung cau hinh:", same); print(json.dumps(spec["bimanual_microwave_cook"], default=float)); os._exit(0)
