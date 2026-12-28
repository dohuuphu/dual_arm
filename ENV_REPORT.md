# Báo cáo môi trường (server 151, 2026-12-28)

## Kết luận

- **Dùng được Isaac Sim trên server này, nhưng phải là bản 6.2, không phải 5.1.0 như ưu tiên ban đầu**, nếu cần camera.
- Isaac Sim 5.1.0 chỉ chạy được phần vật lý. Bật camera là sập vì driver 595.84 không hợp với 5.1; NVIDIA xác nhận ở [IsaacSim#706](https://github.com/isaac-sim/IsaacSim/issues/706) (xem thêm [#677](https://github.com/isaac-sim/IsaacSim/issues/677)).
- Muốn dùng 5.1 đầy đủ (ví dụ đánh giá HandsOn có ảnh) cần admin hạ driver xuống nhánh 580. Việc này ảnh hưởng mọi người dùng máy nên chưa làm.

## Phần cứng và hệ thống

| Mục | Giá trị |
|---|---|
| Hệ điều hành | Ubuntu 24.04.3, kernel 6.8.0-147, glibc 2.39 |
| GPU | 2 × RTX PRO 6000 Blackwell, 97.887 MiB mỗi card |
| Driver / CUDA | 595.84 (open kernel module) / 13.2 |
| CPU / RAM | Xeon w5-3425, 24 luồng / 125 GB, swap 8 GB |
| Ổ đĩa lúc khảo sát | `/` còn 8,8 GB; `/mnt/HDD1` còn 235 GB; quota user 290 GB |
| Quyền | Không sudo, không vào được Docker |
| Có sẵn trước khi cài | conda, uv 0.12.1, git-lfs, ffmpeg, Xvfb. Không có pixi, ROS 2, Isaac Sim hay Isaac Lab |
| Env nghiên cứu khác | conda `RoboTwin`, `cuda128`; `LaWAM/.venv`. Không bị sửa đổi |

Server đang chạy job S151, dùng khoảng 60 GB VRAM mỗi GPU và phần lớn RAM. Mỗi sim nên giới hạn RAM; `run.sh` đặt sẵn 24 GB.

## Hai env đã cài

| | `.venv6` (chính) | `.venv` |
|---|---|---|
| Isaac Sim / Isaac Lab | 6.2.0 / 3.0.0 | 5.1.0 / 2.3.2 |
| Python / torch | 3.12 / 2.11.0 | 3.11 / 2.7.0+cu128 |
| PhysX GPU headless | PASS | PASS |
| Camera RTX headless | **PASS** | **Sập** (driver 595) |
| Dùng cho | robot ghép, camera, `openarm_isaac_lab` | RL của `wuji-isaaclab`, HandsOn (phần không ảnh) |

## Vì sao cần hai env

| Repo | Yêu cầu |
|---|---|
| `openarm_isaac_lab` | Isaac Sim 6.2, Lab 3.0, Python 3.12 |
| `wuji-isaaclab`, HandsOn | Isaac Sim 5.1.0, Lab 2.3.2, Python 3.11 |

File yêu cầu ghi `openarm_isaac_lab` chỉ có OpenArm 1.0. Điều này **không còn đúng**: bản hiện tại (0.2.0) có sẵn task reach, lift, mở ngăn kéo, nâng khay và chuyền bóng cho OpenArm 2.0, nhưng vẫn dùng kẹp chứ không có Wuji Hand.

## Thành phần tái sử dụng được

| Repo | Dùng được gì |
|---|---|
| `openarm_description` | Xacro/mesh OpenArm 2.0, gain và ma sát cho Isaac → đã dùng dựng robot ghép |
| `wuji-description` | URDF/MJCF/USD Hand 2.1, 2.2, 2.3; bản vẽ mount → đã dùng `hand2_2` |
| `openarm_isaac_lab` | 12 task, reward, cấu hình PPO, USD chính hãng (tải từ Hugging Face) |
| `wuji-isaaclab` | Env xoay cube tay phải, gain ngón tay đã tinh chỉnh → đã dùng gain |
| `wuji-sim` | Ví dụ và kiểm tra tự va chạm cho Hand 2 |
| `isaaclab-sim` | Demo quỹ đạo cho Wuji Hand **đời 1**; submodule asset không tải |
| HandsOn | 66 task, 18.000 demo, bộ chuyển đổi policy (xem POLICY_DATASET_REPORT.md) |
| `openarm-vla-rl-deployment` | Mẫu thu demo từ PPO và fine-tune SmolVLA, cho OpenArm 1.0 một tay |

Không repo nào kèm checkpoint cho đúng cấu hình robot này.
