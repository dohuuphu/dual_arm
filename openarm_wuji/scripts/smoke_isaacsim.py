"""Isaac Sim headless + RTX render + PhysX GPU: thả một khối, chụp một ảnh."""
import argparse, sys, time
from isaaclab.app import AppLauncher
ap = argparse.ArgumentParser(); ap.add_argument("--no_cam", action="store_true"); ap.add_argument("--out", default="outputs/smoke/isaacsim.png"); AppLauncher.add_app_launcher_args(ap)
a = ap.parse_args(); a.headless = True; a.enable_cameras = not a.no_cam
t0 = time.time(); app = AppLauncher(a).app; t1 = time.time()
import os, torch, imageio.v2 as iio
import isaaclab.sim as su
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import Camera, CameraCfg
sim = su.SimulationContext(su.SimulationCfg(dt=0.01, device=a.device))
su.GroundPlaneCfg().func("/World/ground", su.GroundPlaneCfg()); l = su.DomeLightCfg(intensity=2500.0); l.func("/World/light", l)
c = RigidObject(RigidObjectCfg(prim_path="/World/cube", spawn=su.CuboidCfg(size=(.2, .2, .2), rigid_props=su.RigidBodyPropertiesCfg(), mass_props=su.MassPropertiesCfg(mass=1.), collision_props=su.CollisionPropertiesCfg(), visual_material=su.PreviewSurfaceCfg(diffuse_color=(.8, .1, .1))), init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, 1.))))
cam = None if a.no_cam else Camera(CameraCfg(prim_path="/World/cam", height=360, width=640, data_types=["rgb"], spawn=su.PinholeCameraCfg()))
T = lambda x: getattr(x, 'torch', x)  # Lab 3.0 trả về warp array
sim.reset()
if cam: cam.set_world_poses_from_view(torch.tensor([[1.5, 1.5, 1.]], device=sim.device), torch.tensor([[0., 0., .2]], device=sim.device))
for _ in range(150): sim.step(); c.update(.01); cam and cam.update(.01)
z = T(c.data.root_pos_w)[0, 2].item(); img = None
if cam:
    img = T(cam.data.output["rgb"])[0, ..., :3].cpu().numpy()
    os.makedirs(os.path.dirname(a.out), exist_ok=True); iio.imwrite(a.out, img)
ok = abs(z - .1) < .01 and (img is None or img.std() > 5)
print(f"RESULT smoke {'PASS' if ok else 'FAIL'} device={sim.device} khoi_dong={t1 - t0:.0f}s z={z:.4f} (dung 0.1) img_std={None if img is None else round(float(img.std()), 1)}", flush=True)
os._exit(0 if ok else 1)
