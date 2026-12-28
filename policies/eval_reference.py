"""Đối chứng: chạy checkpoint trong sim MuJoCo gốc của DexJoCo-X với tay Wuji (đúng phân phối lúc train)."""
import argparse, json, os, sys, time
os.environ["MUJOCO_GL"] = "egl"; R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--episodes", type=int, default=5); ap.add_argument("--start", type=int, default=0); ap.add_argument("--port", type=int, default=int(os.environ.get("DUALARM_PORT", 8765))); ap.add_argument("--max-steps", type=int, default=0); a = ap.parse_args()
out = R + "/outputs/groot_ref"; os.makedirs(out, exist_ok=True); os.chdir(R + "/repos/DexJoCo-X"); sys.path[:0] = ["evaluation", "."]; sys.dont_write_bytecode = True
import imageio.v2 as iio, numpy as np
from multiprocessing.connection import Client
from runtime import PROTOCOL, Runtime
c = Client(("127.0.0.1", a.port), authkey=os.environ.get("DUALARM_AUTHKEY", "dualarm").encode()); ti = list(PROTOCOL["tasks"]).index(a.task); res = []
r = Runtime(a.task, "wuji", 0, "arm40_v1")
from dexjoco.benchmark6.environments import HORIZONS
H = a.max_steps or HORIZONS[a.task]
for ep in range(a.start, a.start + a.episodes):
    r.e.reset(seed=10_000_000 + ti * 1000 + ep); wr = iio.get_writer(f"{out}/{a.task}_{ep:03d}.mp4", fps=20, macro_block_size=8); t = time.time(); k = 0; ok = end = False; clip = 0
    while k < H and not end:
        o = r.observation()
        x = c_in = dict(state=o["state"], images={"front": o["base"], "wrist_right": o["wrist_right"], "wrist_left": o["wrist_left"]}, task=a.task, prompt="Embodiment: wuji. " + o["prompt"], seed=ep * 1000 + k)
        c.send(x); y = c.recv()
        if "error" in y: raise RuntimeError(y["error"])
        for u in y["actions"][:8]:
            ok, term, trunc, n, _ = r.step(u); clip += n; k += 1
            if k % 2 == 0: r.renderer.update_scene(r.e._data, camera=r.cameras["front"]["camera_name"]); wr.append_data(np.hstack([r.renderer.render(), o["wrist_right"], o["wrist_left"]]))
            if ok or term or trunc or k >= H: end = True; break
    wr.close(); res.append(ok); print(f"RESULT ref {a.task} ep{ep} {'THANH CONG' if ok else 'that bai'} {k}/{H} buoc clip={clip} {time.time() - t:.0f}s", flush=True)
print(f"RESULT ref TONG {a.task}: {sum(res)}/{len(res)}", flush=True); os._exit(0)
