# Mô phỏng OpenArm 2.0 ×2 + Wuji Hand 2.2 ×2 trên Isaac Lab

Robot ghép 54 khớp, bàn, một vật và 4 camera RGB. Chạy trên Isaac Sim 6.2.0 + Isaac Lab 3.0.0 (`.venv6`).

## Dựng trên server mới

Repo và gói được tải theo phiên bản ghim trong `setup.sh`. Server đã có runtime chung thì dùng `join.sh`, xem [README.md](README.md).

```bash
git clone <url> dual_arm && cd dual_arm    # ổ đĩa còn ít nhất 80 GB
./setup.sh           # chạy lại an toàn, bước đã xong sẽ được bỏ qua
./setup.sh test      # test URDF, nhiều env, điều khiển khớp, IK và gắp
```

- Cần sẵn: `uv`, `git`, `git-lfs`, driver NVIDIA ≥ 580.65.06, GPU có nhân RT, systemd user. Không cần sudo hay Docker.
- Chạy nền: `systemd-run --user --unit=dualarm-setup --working-directory=$PWD $PWD/setup.sh`
- Lỗi đã gặp và cách xử lý: mục ISSUES (I01–I25) ở đầu `setup.sh`.
- Không dùng được git: `./setup.sh pack` tạo `setup_standalone.sh`, một file nhúng sẵn mã; chép sang thư mục trống rồi chạy.
- Env và checkpoint GR00T cho `policies/`: `./setup.sh groot` (bước này **chưa chạy thử từ đầu**).

## Chạy

```bash
./run.sh joint openarm_wuji/scripts/smoke_tests.py --suite joint
./run.sh ik    openarm_wuji/scripts/smoke_tests.py --suite ik
./run.sh hands openarm_wuji/scripts/wuji_hands_demo.py
./run.sh sweep openarm_wuji/scripts/grasp_sweep.py
```

`run.sh <tên> <script> [tham số]` chạy trong unit systemd `dualarm-<tên>`, giới hạn 24 GB RAM, log ở `logs/<tên>.log`. Biến tuỳ chọn: `GPU=0|1`, `MEM=32G`, `T=<giây tối đa>`, `BG=1` (chạy nền), `V=.venv` (Isaac Sim 5.1, chỉ vật lý).

## Giao diện điều khiển

Task: `OpenArm-Wuji-Tabletop-{JointPos,IK}[-Cam]-v0`.

| | Action (54) |
|---|---|
| JointPos | góc tuyệt đối (rad): tay trái 7, tay phải 7, bàn tay trái 20, bàn tay phải 20 |
| IK | pose TCP trái (xyz + quaternion xyzw), pose TCP phải, 40 góc ngón; tính trong khung gốc robot |

Observation: vector 183 chiều và ảnh `head`, `scene`, `wrist_left`, `wrist_right` (mặc định 640×480; smoke test dùng 480×360).

## Kết quả đo

| Kiểm tra | Kết quả | Video / dữ liệu |
|---|---|---|
| Robot ghép | PASS: 54 khớp, 72 link, 16,14 kg, giới hạn khớp khớp với URDF nguồn, 4 ảnh có nội dung | `outputs/joint/` |
| Đứng yên, bám quỹ đạo sin | PASS: sai số RMS tối đa 0,055 rad (tay), 0,076 rad (ngón) | `outputs/joint/*.mp4` |
| Mở/nắm; từng ngón độc lập | PASS: sai tối đa 0,004 rad; ngón khác không bị kéo theo | `outputs/joint/*.mp4` |
| Reach IK một tay / hai tay | PASS: sai số ≤ 0,2 mm, ≤ 0,001 rad | `outputs/ik/reach_*.mp4` |
| Gắp và nhấc (tay phải, trụ) | PASS: nhấc 15,5 cm, không rơi | `outputs/ik/grasp_lift.mp4` |
| Gắp lặp trong smoke test, vật lệch ngẫu nhiên ±2 cm | PASS: 6/6, nhấc 15,4–15,6 cm | `outputs/ik/grasp_repeat.mp4` |
| Gắp trên nhiều env, vật lệch ngẫu nhiên ±2 cm | 62/64 (97%) với điểm nắm đang dùng, chọn từ 36 cấu hình | `outputs/ik/grasp_*.json` |
| 16 env song song | PASS: gốc robot đúng vị trí, các env cho cùng kết quả | `tests/test_multi_env.py` |
| Wuji Hand trái + phải, USD gốc | PASS: 40 khớp, sai tối đa 0,0002 rad | `outputs/wuji_hands/sweep.mp4` |
| RL reach hai tay, OpenArm 2.0 (kẹp), 150 iter | 2,8 / 3,1 cm; 0,118 / 0,133 rad | `logs/rsl_rl/openarm_v2_bi_reach/` |
| RL reach một tay, OpenArm **1.0**, 150 iter | Chạy được nhưng **chưa hội tụ**: 6,9 cm; 0,143 rad | `logs/rsl_rl/openarm_reach/` |
| Xoay cube, Wuji tay phải, 5 iter | Pipeline chạy hết; policy **chưa học được gì**; không có video | `logs/rsl_rl/wuji_hand2_reorient/` |
| `setup.sh` từ thư mục trống | PASS trên chính server 151, dùng lại cache gói; **chưa thử trên máy khác** | |

Hai bài RL reach dùng robot có kẹp trong `openarm_isaac_lab`, chỉ để kiểm chứng bộ cài; không phải robot ghép.

## Phải đo trên robot thật trước khi tin vào sim

| Giả định | Sửa ở đâu |
|---|---|
| **Pat nối flange OpenArm – Wuji**: đặt cách tâm cổ tay 45 mm, không xoay, 0,08 kg. Không repo nào có bản vẽ pat này | `openarm_wuji/config/mount.yaml` |
| **Vị trí và góc nhìn 4 camera** là ước lượng, chưa hiệu chuẩn | `openarm_wuji/config/cameras.yaml` |

Sửa `mount.yaml` xong: `rm .done/asset && ./setup.sh asset`, rồi chạy lại `./setup.sh test`.

## Giới hạn

- Trọng lực tắt trên robot, coi như bộ điều khiển thật bù trọng lực hoàn hảo. Vật thể vẫn chịu trọng lực.
- Va chạm dùng convex hull, nên lòng bàn tay và khe ngón đầy hơn thật.
- Gain ngón tay lấy từ tay phải trong `wuji-isaaclab` và dùng cho cả tay trái.
- Bài gắp là quỹ đạo lập trình sẵn, biết trước vị trí vật; không phải policy. Chỉ thử một vật, tay phải.
- Quest 3, Wuji Glove và Anvil Devbox chưa được nối vào sim. Không có lệnh nào gửi tới robot thật.
- Isaac Sim 5.1 sập khi bật camera với driver 595, nên cube reorientation (`wuji-isaaclab`) không có video. Xem `ENV_REPORT.md`.
