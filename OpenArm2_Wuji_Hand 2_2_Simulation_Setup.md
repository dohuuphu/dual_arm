# OpenArm 2.0 + Wuji Hand 2.2 — Simulation Setup

## Objective

Build an Isaac Lab simulation matching our real robot for future VLA deployment, policy evaluation and demonstration collection.

Hardware:
- 2 × OpenArm 2.0
- 2 × Wuji Hand 2.2 Beta
- 4 × RGB cameras
- Meta Quest 3
- Wuji Glove V1.3
- Anvil Devbox 2.0

## Step 1 — Audit existing environment

Before installing anything, inspect:

- OS, GPU, VRAM, NVIDIA driver, CUDA and available disk space.
- Existing Conda, Python, pixi and Docker environments.
- Existing Isaac Sim and Isaac Lab installations, versions and paths.
- Existing robot repositories and assets.
- Verify whether Isaac Sim can actually launch in headless mode.

Reuse existing installations when compatible. Do not modify or break existing research environments.

Preferred versions if a new installation is necessary:
- Isaac Sim 5.1.0
- Isaac Lab 2.3.2
- Python 3.11

Check dependency compatibility before installation.

## Step 2 — Inspect downloaded repositories

Review README, assets, environment configurations, dependencies and available tasks in:

- openarm_description
- openarm_isaac_lab
- wuji-description
- wuji-isaaclab
- isaaclab-sim
- HandsOn
- openarm-vla-rl-deployment

Identify reusable assets, controllers, pretrained checkpoints and dataset collection utilities.

Do not download large datasets yet.

## Step 3 — Validate individual components

Run existing simulation examples:

1. OpenArm single-arm reach.
2. OpenArm bimanual reach.
3. Wuji left-hand and right-hand joint control.
4. Wuji cube reorientation environment.

Check joint limits, actuator settings, collision behavior and simulation stability.

Save screenshots and short videos.

## Step 4 — Build the combined robot

Create a new Isaac Lab project for:

- Dual OpenArm 2.0.
- Dual Wuji Hand 2.2.
- Tabletop manipulation scene.
- Four configurable RGB cameras.

Important: the existing OpenArm Isaac Lab repository targets OpenArm 1.0. Use the official OpenArm 2.0 description instead of silently reusing the older robot geometry.

Verify wrist-to-hand mounting transforms, joint ordering, limits, collision meshes and actuator parameters.

Expected action space: 54 actuated joints. Verify against actual assets.

Keep original repositories unchanged.

## Step 5 — Control and smoke tests

Implement:

- Joint position control for both arms and hands.
- End-effector pose control with IK.
- Independent finger control.
- Reset and observation interfaces.
- RGB camera observations.

Test:
- Single-arm reaching.
- Bimanual reaching.
- Hand opening and closing.
- Simple object grasp and lift.

Record videos and report failures.

## Step 6 — Prepare for policy deployment

Inspect available pretrained policies and datasets.

Check:
- Exact robot embodiment.
- Observation and action formats.
- Checkpoint availability.
- Compatibility with GR00T, ACT, Diffusion Policy and SmolVLA.
- Reusable HandsOn tasks and demonstrations.
- Feasibility of scripted expert, RL expert and Isaac Lab Mimic data collection.

Do not start large-scale training yet.

## Deliverables

- ENV_REPORT.md: existing installations and compatibility.
- SETUP.md: reproducible installation and launch commands.
- Combined robot assets and Isaac Lab environment.
- Smoke-test scripts and recorded videos.
- POLICY_DATASET_REPORT.md: available checkpoints, datasets and recommended next steps.

Execute the setup and tests, not just write a proposal. Report actual results and blockers. Do not send commands to the physical robot.