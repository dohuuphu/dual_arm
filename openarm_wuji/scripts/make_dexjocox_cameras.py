"""Sinh config/cameras_dexjocox.yaml: 3 camera của DexJoCo-X (contract tay Wuji) quy về khung robot mình. Không ước lượng: chỉ đổi hệ toạ độ."""
import json, numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
P = Path(__file__).resolve().parents[1]; c = json.load(open(P.parent / "repos/DexJoCo-X/evaluation/contracts/bimanual_microwave_cook/wuji.json"))["cameras"]
B = json.load(open(P / "config/dexjocox_bridge.json")); f = lambda v: "[" + ", ".join(f"{x:.5f}" for x in v) + "]"
HEAD = "# TỰ SINH bởi scripts/make_dexjocox_cameras.py từ contract DexJoCo-X. Chọn bằng OPENARM_WUJI_CAMERAS=<file>. scene = camera `front` của checkpoint; head = camera thứ 4, CHỈ để xem, không đưa vào GR00T."
VIEW = "head:        {parent: openarm_body_link0, eye: [1.35, -0.75, 0.95], target: [0.30, 0.0, 0.50], up: [0, 0, 1], width: 640, height: 480, hfov: 60}"
def make(shift):
    L = [HEAD, "# Camera cổ tay: " + ("đã dịch theo wrist_cam_shift_tcp trong dexjocox_bridge.json" if shift else "đúng vị trí gốc (bị cổ tay OpenArm che, chỉ để so sánh)"), VIEW]
    def row(name, parent, eye, Rc, fov): L.append(f"{name + ':':13}{{parent: {parent}, eye: {f(eye)}, target: {f(eye - Rc[:, 2])}, up: {f(Rc[:, 1])}, width: 256, height: 256, hfov: {fov}}}")
    k = c["front"]; w, x, y, z = k["quaternion_body_wxyz"]; row("scene", "openarm_body_link0", np.array(k["position_body_m"]) - B["shift"], R.from_quat([x, y, z, w]).as_matrix(), k["vertical_fov_deg"])
    for s in ("left", "right"):
        k = c[f"wrist_{s}"]; M = np.array(B["mount_to_tcp"][s], float); d = np.array(B["wrist_cam_shift_tcp"][s]) * shift
        row(f"wrist_{s}", f"{s[0]}_mount", M.T @ (np.array(k["position_tcp_m"]) + d - B["mount_origin_in_tcp"][s]), M.T @ np.array(k["rotation_tcp"]), k["vertical_fov_deg"])
    return "\n".join(L) + "\n"
(P / "config/cameras_dexjocox.yaml").write_text(make(1)); (P / "config/cameras_dexjocox_exact.yaml").write_text(make(0)); print(make(1))
