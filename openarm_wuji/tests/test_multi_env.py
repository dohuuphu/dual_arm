"""Nhân bản 16 env: mỗi robot phải đứng đúng gốc env của mình và mọi env cho cùng kết quả."""
import argparse, os, traceback
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(ap); a = ap.parse_args(); a.headless = True; app = AppLauncher(a).app
import gymnasium as gym, torch
import openarm_wuji.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from openarm_wuji.robot_cfg import HOME, JOINT_ORDER
def main():
    tid = "OpenArm-Wuji-Tabletop-JointPos-v0"; env = gym.make(tid, cfg=parse_env_cfg(tid, device=a.device, num_envs=16)).unwrapped; env.reset(); r = env.scene["robot"]
    h = torch.tensor([HOME[j] for j in JOINT_ORDER], device=env.device).repeat(16, 1); h[:, 3] = 1.9  # nâng tay trái; 1.2 rad thì ngón út tì lên bàn
    for _ in range(60): env.step(h)
    b = r.data.body_pos_w.torch - env.scene.env_origins[:, None]; base = float(b[:, r.find_bodies("openarm_body_link0")[0][0]].norm(dim=1).max()); spread = float((b - b[:1]).norm(dim=2).max())
    ids = r.find_joints(JOINT_ORDER, preserve_order=True)[0]
    def show(t):
        q = r.data.joint_pos.torch[:, ids]; d = (q - h).abs().max(0).values; k = d.topk(4)
        print("DEBUG", t, [(JOINT_ORDER[i], round(float(d[i]), 3), round(float(q[0, i]), 3), round(float(h[0, i]), 3)) for i in k.indices.tolist()], flush=True)
    show("60 buoc")
    for _ in range(120): env.step(h)
    show("180 buoc")
    zz = [(n, [round(float(v), 3) for v in b0]) for n, b0 in zip(r.body_names, (r.data.body_pos_w.torch[0] - env.scene.env_origins[0]).tolist()) if n.startswith("l_") or "left" in n]
    zz.sort(key=lambda t: t[1][2]); print("DEBUG thap nhat", zz[:6], flush=True)
    j = r.data.joint_pos.torch[:, r.find_joints(JOINT_ORDER, preserve_order=True)[0]]; e = float((j - h).abs().max()); ok = base < 1e-3 and spread < 2e-3 and e < 0.02
    print(f"RESULT multi_env {'PASS' if ok else 'FAIL'} base_lech={base:.4f} m chenh_giua_env={spread:.4f} m loi_khop={e:.4f}", flush=True); return ok
try: ok = main()
except Exception: traceback.print_exc(); ok = False
os._exit(0 if ok else 1)
