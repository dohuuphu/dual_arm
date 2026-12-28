"""ArticulationCfg cho OpenArm 2.0 x2 + Wuji Hand 2.2 x2 và thứ tự 54 khớp chuẩn."""
import json
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

ASSETS = Path(__file__).parent / "assets"
INFO = json.load(open(ASSETS / "urdf/build_info.json"))
FRAMES = INFO["frames"]
FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
_SEG = {"thumb": ("cmc_flex", "cmc_abd", "mcp", "ip")}
_STD = ("mcp_flex", "mcp_abd", "pip", "dip")


def arm_joints(side):
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


def finger_joints(side, finger):
    return [f"{side[0]}_{finger}_{s}" for s in _SEG.get(finger, _STD)]


def hand_joints(side):
    return [j for f in FINGERS for j in finger_joints(side, f)]


# Thứ tự action/obs: tay trái 7, tay phải 7, bàn trái 20, bàn phải 20.
JOINT_ORDER = arm_joints("left") + arm_joints("right") + hand_joints("left") + hand_joints("right")
assert len(JOINT_ORDER) == 54 and set(JOINT_ORDER) == set(INFO["actuated"])

# openarm_v2.0/config/control/control_gains.yaml [isaac] và joint_dynamics.yaml [isaac].
_ARM_KP = (230.0, 230.0, 190.0, 190.0, 30.0, 30.0, 30.0)
_ARM_KD = (20.0, 16.0, 12.0, 12.0, 0.7, 1.05, 1.05)
_ARM_ARMATURE = (0.016, 0.016, 0.03, 0.03, 0.002, 0.002, 0.002)
_ARM_FRICTION = (0.2, 0.2, 0.1, 0.1, 0.04, 0.04, 0.04)
# wuji-isaaclab hand2_constants.HAND2_DRIVE (kp, kd, effort, armature), tay phải; tay trái dùng cùng trị số.
_HAND = {
    "thumb": ((1.354985, 0.04769, 1.02, 0.0005), (2.198821, 0.062838, 0.83, 0.0005), (0.886467, 0.027982, 0.35, 0.0002), (0.654026, 0.020457, 0.21, 0.0002)),
    "index_finger": ((1.345207, 0.047402, 1.05, 0.0005), (0.88946, 0.027239, 0.38, 0.0002), (0.779361, 0.024489, 0.31, 0.0002), (0.656424, 0.020508, 0.30, 0.0002)),
    "middle_finger": ((1.299313, 0.045699, 1.06, 0.0005), (0.942641, 0.027846, 0.39, 0.0002), (0.73725, 0.023408, 0.32, 0.0002), (0.710314, 0.022366, 0.29, 0.0002)),
    "ring_finger": ((1.276892, 0.046209, 1.02, 0.0005), (1.013334, 0.028704, 0.41, 0.0002), (0.859159, 0.027436, 0.28, 0.0002), (0.648064, 0.020448, 0.30, 0.0002)),
    "pinky": ((1.102915, 0.043816, 0.87, 0.0005), (0.910201, 0.026593, 0.36, 0.0002), (0.861968, 0.027476, 0.28, 0.0002), (0.656704, 0.020611, 0.30, 0.0002)),
}
SIDES = ("left", "right")


def _arm(v):
    return {j: v[i] for s in SIDES for i, j in enumerate(arm_joints(s))}


def _hand(k):
    return {j: _HAND[f][i][k] for s in SIDES for f in FINGERS for i, j in enumerate(finger_joints(s, f))}


def _lim(names, key):
    return {j: INFO["limits"][j][key] for j in names}


ARMS, HANDS = arm_joints("left") + arm_joints("right"), hand_joints("left") + hand_joints("right")
HOME = {j: 0.0 for j in JOINT_ORDER} | {"openarm_left_joint4": 1.5708, "openarm_right_joint4": 1.5708}

OPENARM_WUJI_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ASSETS / "usd/openarm_wuji/openarm_wuji.usda"),
        activate_contact_sensors=True,
        # Trọng lực tắt trên robot = giả định bộ điều khiển thật có bù trọng lực. Vật thể vẫn chịu trọng lực.
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(fix_root_link=True, enabled_self_collisions=True, solver_position_iteration_count=16, solver_velocity_iteration_count=1),
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos=HOME, joint_vel={".*": 0.0}),
    actuators={
        "arms": ImplicitActuatorCfg(joint_names_expr=ARMS, stiffness=_arm(_ARM_KP), damping=_arm(_ARM_KD), armature=_arm(_ARM_ARMATURE), friction=_arm(_ARM_FRICTION), effort_limit_sim=_lim(ARMS, "effort"), velocity_limit_sim=_lim(ARMS, "velocity")),
        "hands": ImplicitActuatorCfg(joint_names_expr=HANDS, stiffness=_hand(0), damping=_hand(1), effort_limit_sim=_hand(2), armature=_hand(3), friction=0.0, velocity_limit_sim=_lim(HANDS, "velocity")),
    },
    soft_joint_pos_limit_factor=1.0,
)
