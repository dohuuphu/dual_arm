"""URDF ghép -> USD (Isaac Lab UrdfConverter), rồi gắn cặp loại trừ va chạm của Wuji."""
import argparse, json, os, shutil
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(ap); a = ap.parse_args(); a.headless = True
app = AppLauncher(a).app
from pathlib import Path
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from pxr import Usd, UsdPhysics
A = Path(__file__).resolve().parents[1] / "src/openarm_wuji/assets"
info = json.load(open(A / "urdf/build_info.json"))
shutil.rmtree(A / "usd", ignore_errors=True)  # nếu không, importer ghi sang openarm_wuji_1 và env vẫn dùng bản cũ
c = UrdfConverter(UrdfConverterCfg(
    asset_path=str(A / "urdf/openarm_wuji.urdf"), usd_dir=str(A / "usd"), usd_file_name="openarm_wuji.usd", force_usd_conversion=True,
    fix_base=False, merge_fixed_joints=False, self_collision=True, collision_type="Convex Hull", run_asset_transformer=False,
    joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=10.0, damping=1.0))))
s = Usd.Stage.Open(c.usd_path); body = {p.GetName(): p for p in s.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
pairs = [tuple(x) for x in info["hand_exclude_pairs"]]
for x, y in pairs:
    UsdPhysics.FilteredPairsAPI.Apply(body[x]).CreateFilteredPairsRel().AddTarget(body[y].GetPath())
# I17: Lab dời articulation root lên prim cha khi fix_root_link=True, nhưng không xoá được thuộc tính nằm trong layer tham chiếu
for p in s.Traverse():
    if "NewtonArticulationRootAPI" in p.GetAppliedSchemas():
        p.RemoveProperty("newton:selfCollisionEnabled"); p.RemoveAppliedSchema("NewtonArticulationRootAPI")
s.GetRootLayer().Save()
root = s.GetDefaultPrim().GetPath().pathString
json.dump({k: p.GetPath().pathString[len(root):] for k, p in body.items()}, open(A / "usd/bodies.json", "w"), indent=1)
J = [p for p in s.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
print(f"RESULT convert bodies={len(body)} revolute={len(J)} pairs={len(pairs)} -> {c.usd_path}", flush=True)
os._exit(0 if len(J) == 54 else 1)
