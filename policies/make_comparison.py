"""Ghép ảnh so sánh camera: trên là sim gốc DexJoCo-X, dưới là Isaac Lab. Kèm bản sau tiền xử lý eval của GR00T (crop giữa 95%)."""
import cv2, numpy as np, os
from PIL import Image, ImageDraw, ImageFont
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/outputs/camera_compare/"; V = ("front", "wrist_right", "wrist_left"); T = ("bimanual_microwave_cook", "bimanual_photograph", "bimanual_unlock_ipad")
rd = lambda f: cv2.cvtColor(cv2.imread(D + f), cv2.COLOR_BGR2RGB); F = ImageFont.load_default(size=15); G = 26
def pre(im): n = int(256 * .95); o = (256 - n) // 2; return cv2.resize(im[o:o + n, o:o + n], (256, 256), interpolation=cv2.INTER_LINEAR)
def grid(rows, cols, out):
    W = 256 * len(cols) + 6 * (len(cols) - 1); c = Image.new("RGB", (W, (256 + G) * len(rows)), "white"); d = ImageDraw.Draw(c)
    for i, (lab, ims) in enumerate(rows):
        for j, im in enumerate(ims): c.paste(Image.fromarray(im), (j * 262, i * (256 + G) + G)); d.text((j * 262 + 4, i * (256 + G) + 4), f"{lab} | {cols[j]}", fill="black", font=F)
    c.save(D + out)
ours = [rd(f"ours_{v}.png") for v in V]; ex = [ours[0], rd("ours_wrist_right_exact.png"), rd("ours_wrist_left_exact.png")]; ref = {t: [rd(f"ref_{t}_{v}.png") for v in V] for t in T}
grid([("DexJoCo-X", ref[T[0]]), ("Isaac (used)", ours), ("Isaac (exact pose)", ex)], V, "side_by_side.png")
for j, v in enumerate(V): grid([("", [ref[T[0]][j], ours[j]])], ("DexJoCo-X " + v, "Isaac " + v), f"side_by_side_{v}.png")
grid([("ref " + t[9:18], ref[t]) for t in T] + [("Isaac", ours)], V, "side_by_side_all_tasks.png")
grid([("GR00T input ref", [pre(x) for x in ref[T[0]]]), ("GR00T input Isaac", [pre(x) for x in ours])], V, "side_by_side_after_preprocess.png")
