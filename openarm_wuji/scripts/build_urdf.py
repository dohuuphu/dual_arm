"""Ghép OpenArm 2.0 (hai tay, bỏ kẹp) + Wuji Hand 2.2 trái/phải thành một URDF tự chứa mesh.

Nguồn: repos/openarm_description (xacro) và repos/wuji-description (URDF hand2_2), chỉ đọc.
Kết quả: src/openarm_wuji/assets/urdf/{openarm_wuji.urdf,meshes/,build_info.json}
"""
import argparse, json, math, os, shutil, sys, tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import yaml, xacro, xacro.substitution_args as subst

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parent
OA, WJ = ROOT / "repos/openarm_description", ROOT / "repos/wuji-description/hand2/hand2_2/body"
ap = argparse.ArgumentParser()
ap.add_argument("--mount_cfg", default=str(PKG / "config/mount.yaml"))
ap.add_argument("--out", default=str(PKG / "src/openarm_wuji/assets/urdf"))
a = ap.parse_args()
mount = yaml.safe_load(open(a.mount_cfg))
out = Path(a.out)
shutil.rmtree(out / "meshes", ignore_errors=True)
(out / "meshes").mkdir(parents=True, exist_ok=True)

# 1. Preset riêng trong cây symlink tạm, không ghi vào repo gốc.
stage = Path(tempfile.mkdtemp())
for n in ("assets", "urdf"):
    (stage / n).symlink_to(OA / n)
(stage / "presets").mkdir()
p = yaml.safe_load(open(OA / "presets/v2/default_bimanual.yaml"))
keep = ["body", "primary_arm", "secondary_arm", "body_camera_mount"]
p["robot"].update(name="openarm_wuji", components=keep)
for arm in ("primary_arm", "secondary_arm"):
    p[arm]["collisions"] = "split_isaac"
p = {k: v for k, v in p.items() if k in keep + ["robot"]}
yaml.safe_dump(p, open(stage / "presets/openarm_wuji.yaml", "w"))
real = subst._eval_find
subst._eval_find = lambda pkg: str(stage) if pkg == "openarm_description" else real(pkg)
doc = xacro.process_file(str(stage / "urdf/openarm.urdf.xacro"), mappings={"robot_preset": "openarm_wuji", "ros2_control": "false"})
robot = ET.fromstring(doc.toxml())
links = {l.get("name") for l in robot.findall("link")}

def fixed(name, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    j = ET.SubElement(robot, "joint", name=name, type="fixed")
    ET.SubElement(j, "parent", link=parent); ET.SubElement(j, "child", link=child)
    ET.SubElement(j, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))

# 2. Pat nối + bàn tay. Gốc link7 = tâm cổ tay (giao trục J6/J7); ngón tay hướng -Z, ngón cái phía +X.
for side, s in (("left", "l"), ("right", "r")):
    m = mount[side]
    wrist = f"openarm_{side}_link7"
    if wrist not in links:
        sys.exit(f"thiếu {wrist}; có: {sorted(links)}")
    d = m["flange_offset_xyz"]
    b = wrist  # pat nối nằm luôn trong link7: link7 gốc rỗng, PhysX sẽ tự gán 1 kg nếu để vậy
    l = next(x for x in robot.findall("link") if x.get("name") == wrist)
    I = ET.SubElement(l, "inertial"); mass = mount["bracket_mass"]
    ET.SubElement(I, "origin", xyz=f"0.008 0 {d[2] / 2}", rpy="0 0 0"); ET.SubElement(I, "mass", value=str(mass))
    ET.SubElement(I, "inertia", ixx=str(mass * 5e-4), iyy=str(mass * 5e-4), izz=str(mass * 5e-4), ixy="0", ixz="0", iyz="0")
    top = d[2] + 0.005
    boxes = [((0.0205 + 0.004, 0, 0), (0.008, 0.034, 0.034)), ((0.0205 + 0.0055, 0, top / 2), (0.011, 0.016, abs(top))),
             ((d[0] , d[1], d[2] + 0.0025), (0.056, 0.056, 0.005))]
    for tag in ("visual", "collision"):
        for i, (c, sz) in enumerate(boxes):
            v = ET.SubElement(l, tag, name=f"{b}_{tag}_{i}"); ET.SubElement(v, "origin", xyz="%g %g %g" % c, rpy="0 0 0")
            ET.SubElement(ET.SubElement(v, "geometry"), "box", size="%g %g %g" % sz)
            if tag == "visual":
                ET.SubElement(ET.SubElement(v, "material", name="bracket_grey"), "color", rgba="0.35 0.35 0.38 1")
    hand = ET.parse(WJ / f"urdf/{side}.urdf").getroot()
    for mesh in hand.iter("mesh"):
        mesh.set("filename", str((WJ / "urdf" / mesh.get("filename")).resolve()))
    for e in list(hand):
        robot.append(e)
    fixed(f"openarm_{side}_wuji_mount_joint", b, f"{s}_mount", d, [math.radians(x) for x in m["flange_rpy_deg"]])

# 2b. Bỏ link không có khối lượng (khung toạ độ thuần, world): PhysX gán 1 kg cho body rỗng. Offset lưu ở frames.
def T(j):
    o = j.find("origin"); M = np.eye(4)
    if o is not None:
        M[:3, :3] = R.from_euler("xyz", [float(x) for x in o.get("rpy", "0 0 0").split()]).as_matrix()
        M[:3, 3] = [float(x) for x in o.get("xyz", "0 0 0").split()]
    return M
frames = {}
for l in [x for x in robot.findall("link") if x.find("inertial") is None]:
    n = l.get("name")
    up = next((j for j in robot.findall("joint") if j.find("child").get("link") == n), None)
    assert up is None or up.get("type") == "fixed", n
    for j in [j for j in robot.findall("joint") if j.find("parent").get("link") == n]:
        if up is None:
            assert np.allclose(T(j), np.eye(4)); robot.remove(j); continue
        M = T(up) @ T(j); j.find("parent").set("link", up.find("parent").get("link")); o = j.find("origin")
        o.set("xyz", " ".join(map(str, M[:3, 3]))); o.set("rpy", " ".join(map(str, R.from_matrix(M[:3, :3]).as_euler("xyz"))))
    if up is not None:
        M = T(up); q = R.from_matrix(M[:3, :3]).as_quat()
        frames[n] = dict(parent=up.find("parent").get("link"), pos=M[:3, 3].tolist(), quat_wxyz=[q[3], *q[:3]]); robot.remove(up)
    robot.remove(l)

# 3. Gom mesh về đường dẫn tương đối để asset chép sang máy khác được.
seen = {}
for mesh in robot.iter("mesh"):
    f = mesh.get("filename").replace("package://openarm_description", str(OA)).replace("file://", "")
    f = str(Path(f).resolve())
    if f not in seen:
        rel = Path(f).relative_to((ROOT / "repos").resolve()).as_posix().replace("/", "__").lower()
        rel = rel.replace("openarm_description__assets__", "oa_").replace("wuji-description__hand2__hand2_2__body__meshes__", "wuji_").replace("-", "_")
        shutil.copyfile(f, out / "meshes" / rel); seen[f] = rel
    mesh.set("filename", "meshes/" + seen[f])

names = [j.get("name") for j in robot.findall("joint")]
ln = [l.get("name") for l in robot.findall("link")]
assert len(set(names)) == len(names) and len(set(ln)) == len(ln), "trùng tên"
act = [j.get("name") for j in robot.findall("joint") if j.get("type") in ("revolute", "prismatic", "continuous")]
assert len(act) == 54, len(act)
ET.indent(robot); ET.ElementTree(robot).write(out / "openarm_wuji.urdf", encoding="utf-8", xml_declaration=True)
lim = {j.get("name"): {k: float(v) for k, v in j.find("limit").attrib.items()} for j in robot.findall("joint") if j.get("name") in act}
excl = [[e.get("body1"), e.get("body2")] for s in ("left", "right") for e in ET.parse(WJ / f"mjcf/{s}.xml").getroot().iter("exclude")]
# PhysX chỉ tự bỏ va chạm cha-con trực tiếp; MuJoCo gộp link nối cứng trước. Làm giống MuJoCo: loại mọi cặp trong cùng
# nhóm hàn cứng và giữa hai nhóm kề nhau qua một khớp.
grp = {n: n for n in ln}
def find(x):
    while grp[x] != x: x = grp[x]
    return x
J = [(j.get("type"), j.find("parent").get("link"), j.find("child").get("link")) for j in robot.findall("joint")]
for ty, x, y in J:
    if ty == "fixed": grp[find(y)] = find(x)
mem = {}
for n in ln: mem.setdefault(find(n), []).append(n)
direct = {frozenset((x, y)) for _, x, y in J}; pairs = {frozenset(e) for e in excl}
for g in mem.values(): pairs |= {frozenset((x, y)) for x in g for y in g if x != y}
for ty, x, y in J:
    if ty != "fixed": pairs |= {frozenset((u, v)) for u in mem[find(x)] for v in mem[find(y)]}
excl = sorted(sorted(e) for e in pairs - direct)
json.dump(dict(actuated=act, limits=lim, hand_exclude_pairs=excl, mount=mount, frames=frames), open(out / "build_info.json", "w"), indent=1)
shutil.rmtree(stage)
print(f"OK {out}/openarm_wuji.urdf: {len(ln)} link, {len(act)} khớp chủ động, {len(seen)} mesh")
for j in robot.findall("joint"):
    if "wuji" in j.get("name") or "arm_mount" in j.get("name") or "joint7" in j.get("name"):
        print(j.get("name"), j.find("parent").get("link"), "->", j.find("child").get("link"), j.find("origin").attrib)
