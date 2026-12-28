"""Nạp USD gốc Wuji Hand 2.2 trái + phải (không sửa), quét từng khớp tới 80% biên (dạng ngón 25%: quá mức đó ngón chạm ngón bên cạnh), đo sai số, quay video."""
import argparse, json, os, traceback
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(ap); a = ap.parse_args(); a.headless = True; a.enable_cameras = True
app = AppLauncher(a).app
import imageio.v2 as iio, numpy as np, torch
from pathlib import Path
import isaaclab.sim as su
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab_physx.physics import PhysxCfg
from openarm_wuji.robot_cfg import INFO, _hand, _lim, hand_joints
def main():
    B = Path(__file__).resolve().parents[2] / "repos/wuji-description/hand2/hand2_2/body/usd"
    sim = su.SimulationContext(su.SimulationCfg(dt=0.005, device=a.device, physics=PhysxCfg()))
    g = su.GroundPlaneCfg(); g.func("/World/ground", g); l = su.DomeLightCfg(intensity=1800.0); l.func("/World/light", l)
    H = {}
    for s, y in (("left", 0.13), ("right", -0.13)):
        J = hand_joints(s); pick = lambda d: {k: v for k, v in d.items() if k in J}
        H[s] = Articulation(ArticulationCfg(prim_path=f"/World/{s}", spawn=su.UsdFileCfg(usd_path=str(B / s / "wujihand2_2.usd"), rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=True), articulation_props=su.ArticulationRootPropertiesCfg(fix_root_link=True)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0, y, 0.15), rot=(1.0, 0.0, 0.0, 0.0)),
            actuators={"f": ImplicitActuatorCfg(joint_names_expr=J, stiffness=pick(_hand(0)), damping=pick(_hand(1)), effort_limit_sim=pick(_hand(2)), armature=pick(_hand(3)), velocity_limit_sim=_lim(J, "velocity"))}))
    cam = Camera(CameraCfg(prim_path="/World/cam", width=640, height=480, data_types=["rgb"], update_period=0.0, spawn=su.PinholeCameraCfg()))
    sim.reset(); d = sim.device
    cam.set_world_poses_from_view(torch.tensor([[0.65, 0.0, 0.45]], device=d), torch.tensor([[0.0, 0.0, 0.22]], device=d))
    os.makedirs("outputs/wuji_hands", exist_ok=True); w = iio.get_writer("outputs/wuji_hands/sweep.mp4", fps=20); err, lim = {}, {}
    ids = {s: H[s].find_joints(hand_joints(s), preserve_order=True)[0] for s in H}
    for s in H: lim[s] = float(np.abs(H[s].data.joint_pos_limits.torch[0, ids[s]].cpu().numpy() - np.array([[INFO["limits"][j]["lower"], INFO["limits"][j]["upper"]] for j in hand_joints(s)])).max())
    def run(t, n):
        for k in range(n):
            for s in H: H[s].actuators.target_command.set_position_index(value=t[s].view(1, -1), joint_ids=ids[s]); H[s].write_data_to_sim()
            r = k % 10 == 9; sim.step(render=r)
            for s in H: H[s].update(0.005)
            if r: cam.update(0.05); w.append_data(cam.data.output["rgb"].torch[0, ..., :3].cpu().numpy().astype(np.uint8))
    z = {s: torch.zeros(20, device=d) for s in H}; run(z, 40)
    for i in range(20):
        t = {s: z[s].clone() for s in H}
        for s in H: t[s][i] = (0.25 if "abd" in hand_joints(s)[i] and "thumb" not in hand_joints(s)[i] else 0.8) * INFO["limits"][hand_joints(s)[i]]["upper"]
        run(t, 60)
        for s in H: err[hand_joints(s)[i]] = round(float((H[s].data.joint_pos.torch[0, ids[s]] - t[s]).abs()[i]), 4)
        run(z, 30)
    w.close(); m = max(err, key=err.get); ok = err[m] < 0.05 and max(lim.values()) < 1e-2 and len(err) == 40
    json.dump(dict(ok=ok, err=err, lim_err=lim), open("outputs/wuji_hands/results.json", "w"), indent=1)
    print(f"RESULT wuji_hands {'PASS' if ok else 'FAIL'} so_khop={len(err)} max_err={err[m]} ({m}) lim_err={lim} >0.05: {[k for k, v in err.items() if v > 0.05]}", flush=True); return ok
try: ok = main()
except Exception: traceback.print_exc(); ok = False
os._exit(0 if ok else 1)
