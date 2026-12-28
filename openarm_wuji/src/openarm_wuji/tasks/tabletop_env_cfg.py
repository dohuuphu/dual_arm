"""Cảnh bàn thao tác cho robot 54 khớp. Isaac Lab 3.0: quaternion (x, y, z, w).

Action (54) — JointPos: góc khớp tuyệt đối [rad] theo robot_cfg.JOINT_ORDER.
Action (54) — IK: pose TCP lòng bàn tay trong khung gốc robot, trái(3+4) + phải(3+4), rồi 20 góc bàn trái + 20 góc bàn phải.
"""
import json, math, os
import numpy as np
import yaml
from pathlib import Path
from scipy.spatial.transform import Rotation as R

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from ..robot_cfg import ASSETS, JOINT_ORDER, OPENARM_WUJI_CFG, arm_joints, hand_joints

TABLE_TOP = 0.36
# Tâm vùng nắm trong khung l_wrist / r_wrist.
TCP_OFFSET = {"left": (0.0, -0.045, -0.075), "right": (0.0, 0.045, -0.075)}
CAMERAS = yaml.safe_load(open(Path(__file__).resolve().parents[3] / "config" / os.environ.get("OPENARM_WUJI_CAMERAS", "cameras.yaml")))
BODY_PATH = json.load(open(ASSETS / "usd/bodies.json"))


def camera_cfg(name):
    c = CAMERAS[name]
    eye = np.array(c["eye"], float); z = np.array(c["target"], float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, np.array(c["up"], float)); x /= np.linalg.norm(x)
    q = R.from_matrix(np.stack([x, np.cross(z, x), z], 1)).as_quat()  # khung ROS: +Z nhìn tới, +X phải, +Y xuống
    ap = 20.955
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot" + BODY_PATH[c["parent"]] + f"/cam_{name}", width=c["width"], height=c["height"], data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=ap / 2 / math.tan(math.radians(c["hfov"]) / 2), horizontal_aperture=ap, clipping_range=(0.01, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=tuple(eye.tolist()), rot=tuple(q.tolist()), convention="ros"))


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1800.0, color=(0.95, 0.95, 1.0)))
    robot = OPENARM_WUJI_CFG
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table", init_state=AssetBaseCfg.InitialStateCfg(pos=(0.60, 0.0, TABLE_TOP - 0.02)),
        spawn=sim_utils.CuboidCfg(size=(0.70, 1.20, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.42, 0.30))))
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object", init_state=RigidObjectCfg.InitialStateCfg(pos=(0.46, 0.0, TABLE_TOP + 0.08)),
        spawn=sim_utils.CylinderCfg(
            radius=0.028, height=0.16, rigid_props=sim_utils.RigidBodyPropertiesCfg(), mass_props=sim_utils.MassPropertiesCfg(mass=0.15), collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.9), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.15, 0.08))))


@configclass
class CamSceneCfg(SceneCfg):
    cam_head = camera_cfg("head")
    cam_scene = camera_cfg("scene")
    cam_wrist_left = camera_cfg("wrist_left")
    cam_wrist_right = camera_cfg("wrist_right")


@configclass
class JointActionsCfg:
    joints = mdp.JointPositionActionCfg(asset_name="robot", joint_names=JOINT_ORDER, preserve_order=True, scale=1.0, use_default_offset=False)


def _ik(side):
    return mdp.DifferentialInverseKinematicsActionCfg(
        asset_name="robot", joint_names=arm_joints(side), body_name=f"{side[0]}_wrist",
        body_offset=mdp.DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET[side]),
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls", ik_params={"lambda_val": 0.05}))


def _hand(side):
    return mdp.JointPositionActionCfg(asset_name="robot", joint_names=hand_joints(side), preserve_order=True, scale=1.0, use_default_offset=False)


@configclass
class IKActionsCfg:
    left_arm = _ik("left")
    right_arm = _ik("right")
    left_hand = _hand("left")
    right_hand = _hand("right")


ORDERED = SceneEntityCfg("robot", joint_names=JOINT_ORDER, preserve_order=True)


@configclass
class ObsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=mdp.joint_pos, params={"asset_cfg": ORDERED})
        joint_vel = ObservationTermCfg(func=mdp.joint_vel, params={"asset_cfg": ORDERED})
        wrist_pose = ObservationTermCfg(func=mdp.body_pose_w, params={"asset_cfg": SceneEntityCfg("robot", body_names=["l_wrist", "r_wrist"], preserve_order=True)})
        object_pos = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("object")})
        object_quat = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object")})
        actions = ObservationTermCfg(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy = PolicyCfg()


def _img(n):
    return ObservationTermCfg(func=mdp.image_rgb, params={"sensor_cfg": SceneEntityCfg(f"cam_{n}"), "normalize": False})


@configclass
class CamObsCfg(ObsCfg):
    @configclass
    class ImagesCfg(ObservationGroupCfg):
        head = _img("head")
        scene = _img("scene")
        wrist_left = _img("wrist_left")
        wrist_right = _img("wrist_right")

        def __post_init__(self):
            self.concatenate_terms = False

    images = ImagesCfg()


@configclass
class EventsCfg:
    reset_all = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")
    reset_object = EventTermCfg(func=mdp.reset_root_state_uniform, mode="reset", params={"pose_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02)}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object")})


@configclass
class RewardsCfg:
    alive = RewardTermCfg(func=mdp.is_alive, weight=0.0)  # chưa định nghĩa nhiệm vụ RL


@configclass
class TerminationsCfg:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    object_fell = TerminationTermCfg(func=mdp.root_height_below_minimum, params={"minimum_height": 0.2, "asset_cfg": SceneEntityCfg("object")})


@configclass
class JointPosEnvCfg(ManagerBasedRLEnvCfg):
    scene = SceneCfg(num_envs=1, env_spacing=3.0)
    observations = ObsCfg()
    actions = JointActionsCfg()
    events = EventsCfg()
    rewards = RewardsCfg()
    terminations = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4  # 200 Hz vật lý / 50 Hz điều khiển
        self.episode_length_s = 60.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = PhysxCfg(bounce_threshold_velocity=0.2)
        self.num_rerenders_on_reset = 2


@configclass
class IKEnvCfg(JointPosEnvCfg):
    actions = IKActionsCfg()


@configclass
class JointPosCamEnvCfg(JointPosEnvCfg):
    scene = CamSceneCfg(num_envs=1, env_spacing=3.0)
    observations = CamObsCfg()


@configclass
class IKCamEnvCfg(JointPosCamEnvCfg):
    actions = IKActionsCfg()
