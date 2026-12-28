"""Zero-shot GR00T N1.7 (DexJoCo-X) trên robot ghép trong Isaac: gắp trụ đỏ. Cần policies/serve_groot.py đang chạy.
Hai tay điều khiển bằng IK; delta TCP của policy nhân gain đo từ bộ điều khiển gốc rồi cộng dồn vào điểm đặt (giới hạn cách thực tế 4 cm)."""
import argparse, json, os, time, traceback
os.environ["OPENARM_WUJI_CAMERAS"] = "cameras_dexjocox.yaml"
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=int(os.environ.get("DUALARM_PORT", 8765))); ap.add_argument("--episodes", type=int, default=5); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--case", default="food"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--compare", action="store_true")
AppLauncher.add_app_launcher_args(ap); a = ap.parse_args(); a.headless = True; a.enable_cameras = True; app = AppLauncher(a).app
import gymnasium as gym, imageio.v2 as iio, numpy as np, torch
from multiprocessing.connection import Client
from pathlib import Path
from scipy.spatial.transform import Rotation as R
import openarm_wuji, openarm_wuji.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from openarm_wuji.robot_cfg import HOME, hand_joints
from openarm_wuji.tasks.tabletop_env_cfg import TABLE_TOP, TCP_OFFSET
B = json.load(open(Path(openarm_wuji.__file__).parents[2] / "config/dexjocox_bridge.json")); SH = np.array(B["shift"]); SG = np.array(B["finger_sign"], float)
M = {s: np.array(v, float) for s, v in B["mount_to_tcp"].items()}; O = {s: np.array(v) for s, v in B["mount_origin_in_tcp"].items()}
E = "Embodiment: wuji. "
CASES = {  # tên: (nhóm thống kê, câu lệnh, y của vật)
    "food": ("bimanual_microwave_cook", E + "Put the food in the microwave, close its door, and press start.", -0.15),
    "pick": ("bimanual_microwave_cook", E + "Pick up the red cylinder with the right hand and lift it.", -0.15),
    "tablet": ("bimanual_unlock_ipad", E + "Lift the tablet off its stand with the left hand and hold it steadily, then press 1, 2, and 3 with the right hand.", 0.15)}
CASES["oracle"] = CASES["pick"]  # không dùng policy: lệnh cùng định dạng, nhắm thẳng tới vật, để kiểm cầu nối action
grp, prompt, oy = CASES[a.case]; OUT = "outputs/groot_zeroshot"; os.makedirs(OUT, exist_ok=True)
tid = "OpenArm-Wuji-Tabletop-IK-Cam-v0"; cfg = parse_env_cfg(tid, device=a.device, num_envs=1); cfg.decimation = 10; cfg.sim.render_interval = 10  # 20 Hz như lúc train
cfg.scene.object.init_state.pos = (0.44, oy, TABLE_TOP + 0.08)
cfg.scene.table.spawn.visual_material.diffuse_color = (0.9, 0.9, 0.9)  # bàn trắng như lúc train
if a.compare:  # thêm 2 camera cổ tay đúng vị trí gốc để so sánh
    import yaml
    from openarm_wuji.tasks import tabletop_env_cfg as C
    EX = yaml.safe_load(open(Path(openarm_wuji.__file__).parents[2] / "config/cameras_dexjocox_exact.yaml"))
    for w in ("wrist_right", "wrist_left"): C.CAMERAS["x_" + w] = EX[w]; setattr(cfg.scene, "x_" + w, C.camera_cfg("x_" + w))
if a.compare:  # mặc định Isaac chỉ đọc pose camera lúc khởi tạo -> bật cập nhật để đo đúng khi tay đã di chuyển
    for n in ("cam_scene", "cam_head", "cam_wrist_right", "cam_wrist_left", "x_wrist_right", "x_wrist_left"): getattr(cfg.scene, n).update_latest_camera_pose = True
env = gym.make(tid, cfg=cfg).unwrapped; env.reset(); rb, ob = env.scene["robot"], env.scene["object"]; T = lambda x: x.torch[0].cpu().numpy().astype(float)
bid = {n: rb.find_bodies(n)[0][0] for n in ("l_wrist", "r_wrist", "l_mount", "r_mount")}; hid = {s: rb.find_joints(hand_joints(s), preserve_order=True)[0] for s in M}
lim = {s: rb.data.joint_pos_limits.torch[0, hid[s]].cpu().numpy() for s in M}
def body(n): return T(rb.data.body_pos_w)[bid[n]], R.from_quat(T(rb.data.body_quat_w)[bid[n]]).as_matrix()
def tcp(s):  # pose TCP kiểu DexJoCo-X, trong hệ robot mình
    p, Q = body(s[0] + "_mount"); Rt = Q @ M[s].T; return p - Rt @ O[s], Rt
rel = {}
for s in M:  # điểm IK (khung wrist) theo TCP kiểu DexJoCo-X: hằng số vì hàn cứng
    p, Rt = tcp(s); pw, Qw = body(s[0] + "_wrist"); rel[s] = (Rt.T @ (pw + Qw @ np.array(TCP_OFFSET[s]) - p), Rt.T @ Qw)
def act(tg, fing):
    v = []
    for s in ("left", "right"): p, Rt = tg[s]; v += [*(p + Rt @ rel[s][0]), *R.from_matrix(Rt @ rel[s][1]).as_quat()]
    return torch.tensor(np.r_[v, fing["left"], fing["right"]], dtype=torch.float32, device=env.device)[None]
def fingers(s): return T(rb.data.joint_pos)[hid[s]]
def rotdist(A, Bm): return float(np.linalg.norm(R.from_matrix(A @ Bm.T).as_rotvec()))
def start():
    """Đưa hai tay về tư thế đầu nằm trong phân phối train: lòng bàn tay úp, ngón hướng trước."""
    env.reset(); cur = {s: tcp(s) for s in M}; z = {s: np.zeros(20) for s in M}; goal = {s: (np.array([0.12, 0.27 if s == "left" else -0.27, 0.74]), np.diag([1.0, -1, -1])) for s in M}
    for k in range(70):
        w = min(1, (k + 1) / 45); tg = {s: (cur[s][0] * (1 - w) + goal[s][0] * w, R.from_rotvec(w * R.from_matrix(goal[s][1] @ cur[s][1].T).as_rotvec()).as_matrix() @ cur[s][1]) for s in M}
        ob_, *_ = env.step(act(tg, z))
    pose = ob.data.default_root_pose.torch.clone(); d = (np.random.rand(2) * 2 - 1) * 0.02; pose[0, 0] += d[0]; pose[0, 1] += d[1]  # tay gạt vật lúc di chuyển nên đặt lại, lệch ngẫu nhiên ±2 cm
    ob.write_root_pose_to_sim_index(root_pose=pose); ob.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device))
    for _ in range(10): ob_, *_ = env.step(act(tg, z))
    return ob_, tg, {s: (round(float(np.linalg.norm(tcp(s)[0] - goal[s][0])), 4), round(rotdist(tcp(s)[1], goal[s][1]), 3)) for s in M}
img = lambda o, k: o["images"][k][0, ..., :3].cpu().numpy().astype(np.uint8)
def state():
    x = np.zeros(80)
    for s, b in (("right", 0), ("left", 40)): p, Rt = tcp(s); x[b:b + 3] = p + SH; x[b + 3:b + 6] = R.from_matrix(Rt).as_rotvec(); x[b + 6:b + 26] = fingers(s) * SG
    return x
def compare(o):
    """Lưu ảnh từng camera + so số K / vị trí / hướng nhìn với bản đọc từ sim MuJoCo gốc."""
    D = "outputs/camera_compare/"; ref = json.load(open(D + "reference_cameras.json"))["bimanual_microwave_cook"]; out = {}
    for n, sn in (("front", "cam_scene"), ("wrist_right", "cam_wrist_right"), ("wrist_left", "cam_wrist_left"), ("wrist_right_exact", "x_wrist_right"), ("wrist_left_exact", "x_wrist_left"), ("viz_khong_dua_vao_groot", "cam_head")):
        cam = env.scene[sn]; iio.imwrite(f"{D}ours_{n}.png", cam.data.output["rgb"].torch[0, ..., :3].cpu().numpy().astype(np.uint8)); K = T(cam.data.intrinsic_matrices); p = T(cam.data.pos_w); Q = R.from_quat(T(cam.data.quat_w_ros)).as_matrix(); r = ref.get(n.replace("_exact", ""))
        if r is None: out[n] = dict(size=list(cam.data.output["rgb"].torch.shape[1:3]), chi_de_xem=True); continue
        if n == "front": pr, Rr, P, Q2 = r["pos_world_m"], r["R_world_cam_ros"], p + SH, Q
        else: side = n.split("_")[1]; tp, Rt = tcp(side); pr, Rr, P, Q2 = r["pos_tcp_m"], r["R_tcp_cam_ros"], Rt.T @ (p - tp), Rt.T @ Q
        out[n] = dict(size=list(cam.data.output["rgb"].torch.shape[1:3]), K=K.round(3).tolist(), pos_m=np.round(P, 4).tolist(), view_dir=Q2[:, 2].round(4).tolist(), lech_K_px=round(float(np.abs(K - r["K"]).max()), 3), lech_vi_tri_m=np.round(P - pr, 4).tolist(), lech_goc_rad=round(rotdist(Q2, np.array(Rr)), 5))
        print("RESULT cam", n, json.dumps({k: v for k, v in out[n].items() if k.startswith("lech") or k == "size"}), flush=True)
    json.dump(out, open(D + "ours_cameras.json", "w"), indent=1)
def main():
    c = None if a.dry or a.compare or a.case == "oracle" else Client(("127.0.0.1", a.port), authkey=os.environ.get("DUALARM_AUTHKEY", "dualarm").encode()); res = []
    for ep in range(a.episodes):
        torch.manual_seed(100 + ep); np.random.seed(100 + ep); o, tg, e0 = start(); fr = lambda: np.hstack([img(o, "scene"), img(o, "wrist_right"), img(o, "wrist_left")])
        if ep == 0:
            print("DEBUG tu the dau (m, rad):", e0, "vat", T(ob.data.root_pos_w).round(3).tolist(), "state", state().round(2)[[0, 1, 2, 3, 4, 5, 40, 41, 42, 43, 44, 45]].tolist(), flush=True); iio.imwrite(f"{OUT}/{a.case}_dau.png", fr())
        if a.compare: compare(o); return
        if a.dry: return
        z0 = T(ob.data.root_pos_w)[2]; p0 = T(ob.data.root_pos_w).copy(); wr = iio.get_writer(f"{OUT}/{a.case}_{ep:02d}.mp4", fps=10, macro_block_size=8); wv = iio.get_writer(f"{OUT}/{a.case}_{ep:02d}_xem.mp4", fps=10, macro_block_size=8); dmin = {s: 9.0 for s in M}; up = held = 0; best = 0.0; path = 0.0; sat = []; t = time.time(); k = 0; fell = False
        while k < a.steps and not fell:
            st = state()
            if c is None:
                p, Rt = tcp("right"); u = np.zeros((25, 80)); u[:, 46:66] = 0; u[:, :3] = np.clip(T(ob.data.root_pos_w) + [0, 0.02, 0.06] - (p + Rt @ [0.13, 0, 0.06]), -.08, .08); y = {"actions": u, "state_norm": np.zeros(1)}
            else: c.send(dict(state=st, images={"front": img(o, "scene"), "wrist_right": img(o, "wrist_right"), "wrist_left": img(o, "wrist_left")}, task=grp, prompt=prompt, seed=ep * 1000 + k)); y = c.recv()
            if "error" in y: raise RuntimeError(y["error"])
            sat.append(float((np.abs(y["state_norm"]) > 1.5).mean()))
            for u in y["actions"][:8]:
                f = {}
                for s, b in (("right", 0), ("left", 40)):
                    d = np.clip(u[b:b + 3], -.08, .08); r = np.clip(u[b + 3:b + 6], -.3, .3); p, Rt = tcp(s); np_ = tg[s][0] + B["pos_gain"] * d; g = np_ - p; n = np.linalg.norm(g)
                    if n > .04: np_ = p + g * .04 / n
                    np_[2] = max(np_[2], TABLE_TOP + 0.02); nR = R.from_rotvec(B["rot_gain"] * r).as_matrix() @ tg[s][1]
                    if rotdist(nR, Rt) > .35: nR = tg[s][1]
                    path += float(np.linalg.norm(np_ - tg[s][0])); tg[s] = (np_, nR); f[s] = np.clip(u[b + 6:b + 26] * SG, lim[s][:, 0], lim[s][:, 1])
                o, _, term, trunc, _ = env.step(act(tg, f)); k += 1; q = T(ob.data.root_pos_w); fell = bool(term[0] or trunc[0])
                if fell: break
                for s in M: p, Rt = tcp(s); dmin[s] = min(dmin[s], float(np.linalg.norm(p + Rt @ [0.13, 0, 0.06] - q)))
                h = q[2] - z0; best = max(best, h); up = up + 1 if h > .10 else 0; held = max(held, up)
                if k % 2 == 0: wr.append_data(fr()); wv.append_data(img(o, "head"))
                if held >= 20 or k >= a.steps: break
            if held >= 20: break
        wr.close(); wv.close(); ok = held >= 20; q = p0 if fell else q; r = dict(ep=ep, thanh_cong=ok, nang_max_m=round(best, 3), long_ban_tay_cach_vat_min_m={s: round(v, 3) for s, v in dmin.items()}, vat_xe_dich_m=round(float(np.linalg.norm((q - p0)[:2])), 3), vat_roi_ban=fell, quang_duong_tay_m=round(path, 2), state_ngoai_phan_phoi=round(float(np.mean(sat)), 3), buoc=k)
        res.append(r); json.dump(res, open(f"{OUT}/{a.case}.json", "w"), indent=1); print("RESULT zeroshot", a.case, json.dumps(r), f"{time.time() - t:.0f}s", flush=True)
    print(f"RESULT zeroshot TONG {a.case}: {sum(r['thanh_cong'] for r in res)}/{len(res)}", flush=True)
try: main()
except Exception: traceback.print_exc(); os._exit(1)
os._exit(0)
