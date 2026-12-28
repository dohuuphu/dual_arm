"""Kiểm tra URDF ghép không cần Isaac: 54 khớp, đối xứng trái/phải, hướng ngón/lòng bàn tay, khối lượng, limit khớp nguồn."""
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, yourdfpy
P = Path(__file__).resolve().parents[1]; U = P / "src/openarm_wuji/assets/urdf"; info = json.load(open(U / "build_info.json"))
SRC = P.parent / "repos/wuji-description/hand2/hand2_2/body/urdf"
u = yourdfpy.URDF.load(str(U / "openarm_wuji.urdf"), load_meshes=False, build_scene_graph=True)

def fk(q, link):
    u.update_cfg({j: q.get(j, 0.0) for j in u.actuated_joint_names}); return u.get_transform(link, u.base_link)

def tip(q, side, f):
    fr = info["frames"][f"{side}_{f}_tip"]; return (fk(q, fr["parent"]) @ np.r_[fr["pos"], 1])[:3]

HOME = {"openarm_left_joint4": np.pi / 2, "openarm_right_joint4": np.pi / 2}

def test_dof(): assert len(u.actuated_joint_names) == 54
def test_mass():
    r = ET.parse(U / "openarm_wuji.urdf").getroot(); assert all(l.find("inertial/mass") is not None for l in r.findall("link"))
def test_hand_limits():
    for s in ("left", "right"):
        for j in ET.parse(SRC / f"{s}.urdf").getroot().findall("joint"):
            if j.get("type") == "revolute":
                l = j.find("limit"); g = info["limits"][j.get("name")]; assert g["lower"] == float(l.get("lower")) and g["upper"] == float(l.get("upper"))
def test_mirror():
    for f in ("thumb", "index_finger", "pinky"):
        assert np.allclose(tip(HOME, "l", f) * [1, -1, 1], tip(HOME, "r", f), atol=1e-3)
def test_orientation():  # cẳng tay ngang: ngón hướng +X, ngón cái trên ngón út
    m, w = tip(HOME, "r", "middle_finger"), fk(HOME, "r_mount")[:3, 3]; d = (m - w) / np.linalg.norm(m - w); assert d[0] > 0.95
    assert tip(HOME, "r", "index_finger")[2] > tip(HOME, "r", "pinky")[2]
def test_palm_inward():  # gập ngón -> đầu ngón phải đi về +Y (vào trong)
    c = HOME | {"r_middle_finger_mcp_flex": 1.2}; assert tip(c, "r", "middle_finger")[1] > tip(HOME, "r", "middle_finger")[1] + 0.03

if __name__ == "__main__":
    bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try: f(); print("PASS", n)
            except AssertionError as e: bad += 1; print("FAIL", n, e)
    np.set_printoptions(precision=3, suppress=True)
    for l in ("openarm_left_link1", "openarm_left_link4", "openarm_left_link7", "l_mount", "r_mount", "r_wrist"): print(l, fk(HOME, l)[:3, 3])
    for f in ("thumb", "index_finger", "middle_finger", "pinky"): print("tip r", f, tip(HOME, "r", f))
    print("mirror J1..7 limits"); [print(i, [(round(info["limits"][f"openarm_{s}_joint{i}"][k], 3)) for s in ("left", "right") for k in ("lower", "upper")]) for i in range(1, 8)]
    sys.exit(bad)
