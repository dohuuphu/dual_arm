"""Server GR00T N1.7 (DexJoCo-X, Wuji) cho cả sim gốc lẫn Isaac. Giao thức: multiprocessing.connection trên 127.0.0.1.
Nhận {state[80] vật lý theo arm40_v1, images{front,wrist_right,wrist_left} uint8 256x256, task (nhóm thống kê), prompt} -> action [25,80] vật lý:
mỗi tay 6 delta TCP (m, rad, hệ thế giới DexJoCo-X) + 20 góc ngón Wuji đời 1; tay phải ở 0:26, trái ở 40:66."""
import argparse, json, os, sys, threading, time, traceback
from multiprocessing import AuthenticationError
from multiprocessing.connection import Listener
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/repos/DexJoCo-X"); sys.path.insert(0, R + "/policies/groot_dexjocox/training")
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=int(os.environ.get("DUALARM_PORT", 8765))); ap.add_argument("--device", default="cuda:1"); a = ap.parse_args()
import dexjocox_bimanual_config  # noqa: F401  đăng ký modality NEW_EMBODIMENT
from dataset.tools.normalization import denormalize, normalize
from gr00t.policy.gr00t_policy import Gr00tPolicy
S = json.load(open(R + "/policies/groot_dexjocox/wuji_train_stats.json"))
MASK = np.zeros(200, bool); MASK[0:26] = MASK[40:66] = True
IDX = np.r_[0:32, 40:72]
P = Gr00tPolicy(embodiment_tag="NEW_EMBODIMENT", model_path=R + "/policies/groot_run", device=a.device); lock = threading.Lock()

def infer(o):
    st = S[o["task"] + "/wuji"]
    s = normalize(np.pad(np.asarray(o["state"], np.float32), (0, 120)), MASK, st["state"])[IDX].astype(np.float32)
    ob = {"video": {k: np.ascontiguousarray(o["images"][k])[None, None] for k in ("front", "wrist_right", "wrist_left")},
          "state": {"right": s[None, None, :32], "left": s[None, None, 32:]}, "language": {P.language_key: [[o["prompt"]]]}}
    with lock:
        torch.manual_seed(int(o.get("seed", 0))); act, _ = P.get_action(ob)
    y = np.zeros((act["right"].shape[1], 200), np.float32); y[:, 0:32] = act["right"][0]; y[:, 40:72] = act["left"][0]
    y[:, ~MASK] = 0
    return {"actions": denormalize(y, MASK, st["action"])[:, :80], "state_norm": s}

def client(c):
    try:
        while True:
            o = c.recv()
            try: c.send(infer(o))
            except Exception: c.send({"error": traceback.format_exc()})
    except EOFError: pass
with Listener(("127.0.0.1", a.port), authkey=os.environ.get("DUALARM_AUTHKEY", "dualarm").encode()) as L:
    print(f"RESULT serve san sang cong {a.port}, VRAM {torch.cuda.max_memory_allocated(a.device) / 1e9:.1f} GB", flush=True)
    while True:
        try: conn = L.accept()
        except (AuthenticationError, EOFError, ConnectionError) as e: print(f"tu choi ket noi: {type(e).__name__}", flush=True); continue  # máy chung: client lạ không được làm sập server
        threading.Thread(target=client, args=(conn,), daemon=True).start()
