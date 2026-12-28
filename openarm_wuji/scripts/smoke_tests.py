"""Smoke test robot ghép. --suite joint | ik. Ghi video 4 camera + JSON kết quả vào outputs/<suite>/."""
import argparse, json, math, os, sys, time, traceback
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--suite", choices=("joint", "ik"), required=True); ap.add_argument("--only", default="")
AppLauncher.add_app_launcher_args(ap); a = ap.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import gymnasium as gym, imageio.v2 as iio, numpy as np, torch
import openarm_wuji.tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, quat_error_magnitude, subtract_frame_transforms
from isaaclab_tasks.utils import parse_env_cfg
from openarm_wuji.robot_cfg import FINGERS, HOME, INFO, JOINT_ORDER, finger_joints, hand_joints
from openarm_wuji.tasks.tabletop_env_cfg import TABLE_TOP, TCP_OFFSET

OUT = f"outputs/{a.suite}"; os.makedirs(OUT, exist_ok=True)
tid = {"joint": "OpenArm-Wuji-Tabletop-JointPos-Cam-v0", "ik": "OpenArm-Wuji-Tabletop-IK-Cam-v0"}[a.suite]
cfg = parse_env_cfg(tid, device=a.device, num_envs=1); RS = 5  # render mỗi 5 bước điều khiển (10 Hz) cho nhanh
cfg.sim.render_interval = cfg.decimation * RS
for c in ("cam_head", "cam_scene", "cam_wrist_left", "cam_wrist_right"): setattr(getattr(cfg.scene, c), "width", 480); setattr(getattr(cfg.scene, c), "height", 360); getattr(cfg.scene, c).update_period = cfg.decimation * cfg.sim.dt * RS
env = gym.make(tid, cfg=cfg).unwrapped
obs, _ = env.reset(); robot, obj = env.scene["robot"], env.scene["object"]; dev = env.device
T = lambda x: getattr(x, "torch", x)
IDS = robot.find_joints(JOINT_ORDER, preserve_order=True)[0]; IX = {n: i for i, n in enumerate(JOINT_ORDER)}
home = torch.tensor([HOME[j] for j in JOINT_ORDER], device=dev)
q = lambda: T(robot.data.joint_pos)[0, IDS]
_rf = f"{OUT}/results.json"
res, wr = (json.load(open(_rf)) if a.only and os.path.exists(_rf) else {}), None

def step(act, n=1):
    global obs
    for _ in range(n):
        obs, _, term, trunc, _ = env.step(act.view(1, -1))
        if wr and step.k % RS == 0:
            im = obs["images"]; f = lambda k: im[k][0, ..., :3].cpu().numpy().astype(np.uint8)
            wr.append_data(np.vstack([np.hstack([f("scene"), f("head")]), np.hstack([f("wrist_left"), f("wrist_right")])]))
        step.k += 1
        if bool(term[0]): step.terminated = True
step.k = 0; step.terminated = False

def test(fn):
    global wr, obs
    n = fn.__name__
    if a.only and n not in a.only.split(","): return
    obs, _ = env.reset(); step.terminated = False; wr = iio.get_writer(f"{OUT}/{n}.mp4", fps=10, macro_block_size=8); t = time.time(); k0 = step.k
    try: ok, info = fn()
    except Exception: traceback.print_exc(); ok, info = False, {"loi": traceback.format_exc()[-300:]}
    wr.close(); wr = None
    im = obs["images"]; iio.imwrite(f"{OUT}/{n}.png", np.hstack([im[k][0, ..., :3].cpu().numpy().astype(np.uint8) for k in ("scene", "head", "wrist_left", "wrist_right")]))
    res[n] = dict(ok=bool(ok), **info); print("RESULT", n, "PASS" if ok else "FAIL", json.dumps(info), f"{time.time() - t:.0f}s/{step.k - k0} bước", flush=True)
    json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)

# ---------- joint ----------
def interfaces():
    o = obs["policy"]; img = {k: list(v.shape) for k, v in obs["images"].items()}; std = {k: round(float(v.float().std()), 1) for k, v in obs["images"].items()}
    lim = T(robot.data.joint_pos_limits)[0, IDS].cpu().numpy(); want = np.array([[INFO["limits"][j]["lower"], INFO["limits"][j]["upper"]] for j in JOINT_ORDER])
    mass = float(T(robot.data.body_mass).sum())
    act = env.action_manager.total_action_dim
    return act == 54 and robot.num_joints == 54 and np.allclose(lim, want, atol=1e-3) and all(s > 5 for s in std.values()), dict(action=act, joints=robot.num_joints, obs=list(o.shape), lim_err=float(np.abs(lim - want).max()), mass=round(mass, 2), images=img, img_std=std)

def hold_home():
    step(home, 60); p0 = q().clone(); step(home, 60); e = (q() - home).abs(); v = T(robot.data.joint_vel)[0, IDS].abs().max()
    return e.max() < 0.02 and v < 0.05, dict(max_err=round(float(e.max()), 4), khop=[JOINT_ORDER[i] for i in e.topk(4).indices.tolist()], drift=round(float((q() - p0).abs().max()), 5), max_vel=round(float(v), 4))

def joint_tracking():
    amp = torch.tensor([0.25] * 14 + [0.3] * 40, device=dev); mid = home.clone()
    for j in JOINT_ORDER[:14]:
        if j.endswith("joint2"): mid[IX[j]] = 0.3 * (1 if "right" in j else -1)
    step(mid, 60); err = []
    for k in range(200):
        tgt = mid + amp * math.sin(2 * math.pi * k / 100); step(tgt); err.append((q() - tgt).abs())
    e = torch.stack(err)[20:]; r = e.pow(2).mean(0).sqrt()
    return r[:14].max() < 0.08 and r[14:].max() < 0.1 and not step.terminated, dict(rms_arm=round(float(r[:14].max()), 4), rms_hand=round(float(r[14:].max()), 4), khop_te_nhat=JOINT_ORDER[int(r.argmax())])

CLOSE = {"cmc_flex": 0.5, "cmc_abd": -0.2, "mcp": 0.5, "ip": 0.5, "mcp_flex": 1.1, "mcp_abd": 0.0, "pip": 1.2, "dip": 0.7}
# Kiểu khép + điểm nắm chọn từ grasp_sweep.py (36 cấu hình); kiểm lại 62/64 lần với vật ngẫu nhiên ±2 cm
GRASP = {"cmc_flex": 1.0, "cmc_abd": -0.2, "mcp": 0.6, "ip": 0.6, "mcp_flex": 0.8, "mcp_abd": 0.0, "pip": 1.5, "dip": 0.9}; GX, GY = -0.03, 0.01
def closed(sides=("left", "right"), s=1.0, fingers=FINGERS, C=CLOSE):
    t = home.clone()
    for sd in sides:
        for f in fingers:
            for j in finger_joints(sd, f): t[IX[j]] = s * C[j.split(f + "_")[1]]
    return t

def hand_open_close():
    out = []
    for _ in range(2):
        for s in (1.0, 0.0):
            for k in range(30): step(closed(s=(k + 1) / 30 if s else 1 - (k + 1) / 30))
            step(closed(s=s), 25); out.append(float((q() - closed(s=s))[14:].abs().max()))
    return max(out) < 0.15, dict(max_err_dong=round(max(out[0::2]), 3), max_err_mo=round(max(out[1::2]), 3))

def finger_independent():
    w = {}
    for sd in ("left", "right"):
        for f in FINGERS:
            t = closed((sd,), 0.8, (f,)); step(t, 35); d = (q() - home).abs(); own = [IX[j] for j in finger_joints(sd, f)]
            o = [i for i in range(14, 54) if i not in own]; w[f"{sd[0]}_{f}"] = (round(float((q() - t)[own].abs().max()), 3), round(float(d[o].max()), 3)); step(home, 25)
    return all(x[0] < 0.1 and x[1] < 0.05 for x in w.values()), dict(sai_so_ngon__ngon_khac=w)

# ---------- IK ----------
OFF = {s: torch.tensor([TCP_OFFSET[s]], device=dev, dtype=torch.float) for s in TCP_OFFSET}
BID = {s: robot.find_bodies(f"{s[0]}_wrist")[0][0] for s in TCP_OFFSET}
def tcp(s):
    p = T(robot.data.body_pos_w)[:, BID[s]]; r = T(robot.data.body_quat_w)[:, BID[s]]
    return subtract_frame_transforms(T(robot.data.root_pos_w), T(robot.data.root_quat_w), p + quat_apply(r, OFF[s]), r)
def act(L, Rr, hand=None): h = (home if hand is None else hand)[14:]; return torch.cat([L[0][0], L[1][0], Rr[0][0], Rr[1][0], h])
def goto(cur, goal, n, hand=None, settle=0):
    """Nội suy tuyến tính vị trí, giữ hướng; cur/goal = {side: (pos, quat)}"""
    for k in range(n + settle):
        w = min(1.0, (k + 1) / n); c = {s: (torch.lerp(cur[s][0], goal[s][0], w), goal[s][1]) for s in cur}; step(act(c["left"], c["right"], hand(k) if callable(hand) else hand))
    return goal
def perr(goal, s): p, r = tcp(s); return float((p - goal[s][0]).norm()), float(quat_error_magnitude(r, goal[s][1]))
def shift(g, s, d): g = dict(g); g[s] = (g[s][0] + torch.tensor([d], device=dev), g[s][1]); return g

def _reach(sides):
    cur = base = {s: tuple(x.clone() for x in tcp(s)) for s in ("left", "right")}; E = []
    for dx, dy, dz in ((0.10, 0.0, 0.05), (0.05, 0.08, 0.12), (0.12, 0.05, -0.02)):
        g = base
        for s in sides: g = shift(g, s, (dx, dy if s == "left" else -dy, dz))
        cur = goto(cur, g, 50, settle=40); E.append([perr(g, s) for s in ("left", "right")])
    E = np.array(E); return E[..., 0].max() < 0.01 and E[..., 1].max() < 0.05, dict(pos_err_mm=(E[..., 0] * 1000).round(1).tolist(), rot_err_rad=E[..., 1].round(3).tolist())
def reach_single(): return _reach(("right",))
def reach_bimanual(): return _reach(("left", "right"))

def grasp_lift():
    cur = {s: tuple(x.clone() for x in tcp(s)) for s in ("left", "right")}; o = T(obj.data.root_pos_w)[0].clone(); z0 = float(o[2]); s = "right"
    P = lambda dx, dy, z: {**cur0, s: (torch.tensor([[float(o[0]) + dx, float(o[1]) + dy, z]], device=dev), cur0[s][1])}; cur0 = cur
    zg = TABLE_TOP + 0.10; pre = P(GX - 0.02, GY - 0.11, zg); cur = goto(cur, pre, 60, settle=15); g = P(GX, GY, zg); cur = goto(cur, g, 50, settle=10)
    moved = float((T(obj.data.root_pos_w)[0] - o)[:2].norm())
    grip = lambda k: closed((s,), min(1.0, (k + 1) / 40), C=GRASP); goto(cur, cur, 40, grip, settle=20); full = closed((s,), 1.0, C=GRASP)
    cur = goto(cur, shift(cur, s, (0, 0, 0.15)), 60, full, settle=100)
    p = T(obj.data.root_pos_w)[0]; rel = float((p - (tcp(s)[0][0] + T(robot.data.root_pos_w)[0])).norm()); dz = float(p[2]) - z0
    return dz > 0.10 and rel < 0.08 and not step.terminated, dict(nang_vat_m=round(dz, 3), vat_cach_tcp_m=round(rel, 3), xe_dich_khi_tiep_can_m=round(moved, 3))

def grasp_repeat():
    """Lặp gắp-nhấc 6 lần, vị trí vật ngẫu nhiên ±2 cm mỗi lần reset."""
    global obs
    R_ = []
    for _ in range(6): obs, _ = env.reset(); step.terminated = False; ok, i = grasp_lift(); R_.append((bool(ok), i["nang_vat_m"]))
    n = sum(r[0] for r in R_); return n >= 5, dict(thanh_cong=f"{n}/6", nang_m=[r[1] for r in R_])

for f in {"joint": (interfaces, hold_home, joint_tracking, hand_open_close, finger_independent), "ik": (reach_single, reach_bimanual, grasp_lift, grasp_repeat)}[a.suite]: test(f)
bad = [k for k, v in res.items() if not v["ok"]]
print(f"RESULT TONG {a.suite}: {len(res) - len(bad)}/{len(res)} PASS; loi: {bad}", flush=True); os._exit(1 if bad else 0)
