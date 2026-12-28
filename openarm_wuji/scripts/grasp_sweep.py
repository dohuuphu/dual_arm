"""Quét điểm nắm (dx dọc ngón, dy vào lòng bàn tay) × kiểu khép trên nhiều env song song; vật ngẫu nhiên ±2 cm. --verify "dx,dy,k" để đo tỉ lệ một cấu hình."""
import argparse, itertools, json, os, traceback
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--rep", type=int, default=8); ap.add_argument("--verify", default=""); AppLauncher.add_app_launcher_args(ap); a = ap.parse_args(); a.headless = True
app = AppLauncher(a).app
import gymnasium as gym, torch
import openarm_wuji.tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg
from openarm_wuji.robot_cfg import FINGERS, HOME, JOINT_ORDER, finger_joints
from openarm_wuji.tasks.tabletop_env_cfg import TABLE_TOP, TCP_OFFSET
G = [{"cmc_flex": 0.5, "cmc_abd": -0.2, "mcp": 0.5, "ip": 0.5, "mcp_flex": 1.1, "mcp_abd": 0.0, "pip": 1.2, "dip": 0.7},
     {"cmc_flex": 1.0, "cmc_abd": -0.2, "mcp": 0.6, "ip": 0.6, "mcp_flex": 0.8, "mcp_abd": 0.0, "pip": 1.5, "dip": 0.9},
     {"cmc_flex": 1.0, "cmc_abd": -0.8, "mcp": 0.6, "ip": 0.6, "mcp_flex": 0.8, "mcp_abd": 0.0, "pip": 1.5, "dip": 0.9}]
def main():
    C = [tuple(float(x) for x in a.verify.split(","))] if a.verify else list(itertools.product((-0.03, -0.015, 0.0, 0.015), (-0.01, 0.0, 0.01), range(len(G))))
    n = len(C) * a.rep; tid = "OpenArm-Wuji-Tabletop-IK-v0"; env = gym.make(tid, cfg=parse_env_cfg(tid, device=a.device, num_envs=n)).unwrapped; d = env.device
    env.reset(); rb, ob = env.scene["robot"], env.scene["object"]; org = env.scene.env_origins; P = torch.tensor([c[:2] for c in C], device=d).repeat_interleave(a.rep, 0); K = [int(c[2]) for c in C for _ in range(a.rep)]
    h = torch.tensor([HOME[j] for j in JOINT_ORDER[14:]], device=d).repeat(n, 1); full = h.clone(); ix = {j: i for i, j in enumerate(JOINT_ORDER[14:])}
    for f in FINGERS:
        for j in finger_joints("right", f): full[:, ix[j]] = torch.tensor([G[k][j.split(f + "_")[1]] for k in K], device=d)
    def tcp(s):
        b = rb.find_bodies(f"{s[0]}_wrist")[0][0]; p, q = rb.data.body_pos_w.torch[:, b], rb.data.body_quat_w.torch[:, b]
        return subtract_frame_transforms(rb.data.root_pos_w.torch, rb.data.root_quat_w.torch, p + quat_apply(q, torch.tensor([TCP_OFFSET[s]], device=d).repeat(n, 1)), q)
    L, R0 = tcp("left"), tcp("right"); L = tuple(x.clone() for x in L); cur, rq = R0[0].clone(), R0[1].clone(); o = (ob.data.root_pos_w.torch - org).clone(); died = torch.zeros(n, dtype=torch.bool, device=d)
    def go(g, k, h0, h1, settle=0):
        nonlocal cur
        for i in range(k + settle):
            w = min(1.0, (i + 1) / k); _, _, t, _, _ = env.step(torch.cat([L[0], L[1], torch.lerp(cur, g, w), rq, torch.lerp(h0, h1, w)], 1)); died.logical_or_(t)
        cur = g
    g = torch.stack([o[:, 0] + P[:, 0], o[:, 1] + P[:, 1], torch.full((n,), TABLE_TOP + 0.10, device=d)], 1)
    go(g + torch.tensor([-0.02, -0.11, 0.0], device=d), 60, h, h, 15); go(g, 50, h, h, 10); go(g, 40, h, full, 20); go(g + torch.tensor([0, 0, 0.15], device=d), 60, full, full, 100)
    dz = (ob.data.root_pos_w.torch - org)[:, 2] - o[:, 2]; ok = ((dz > 0.10) & ~died).view(len(C), a.rep).float().mean(1)
    r = sorted(zip(ok.tolist(), C), reverse=True); os.makedirs("outputs/ik", exist_ok=True); json.dump(r, open("outputs/ik/grasp_" + ("verify_" + a.verify if a.verify else "sweep") + ".json", "w"))
    for s, c in r[:12]: print(f"RESULT grasp {s:.2f} dx={c[0]} dy={c[1]} kieu={c[2]} (n={a.rep})", flush=True)
try: main()
except Exception: traceback.print_exc(); os._exit(1)
os._exit(0)
