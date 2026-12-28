import gymnasium as gym

for _id, _cfg in {
    "OpenArm-Wuji-Tabletop-JointPos-v0": "JointPosEnvCfg",
    "OpenArm-Wuji-Tabletop-JointPos-Cam-v0": "JointPosCamEnvCfg",
    "OpenArm-Wuji-Tabletop-IK-v0": "IKEnvCfg",
    "OpenArm-Wuji-Tabletop-IK-Cam-v0": "IKCamEnvCfg",
}.items():
    gym.register(id=_id, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                 kwargs={"env_cfg_entry_point": f"{__name__}.tabletop_env_cfg:{_cfg}"})
