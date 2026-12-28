# Policy và dataset cho OpenArm 2.0 ×2 + Wuji Hand 2.2 ×2

Khảo sát ngày 2026-12-28 từ model card, config và README công khai. Chưa tải hay chạy checkpoint nào; chưa tải dataset lớn.

## Kết luận

- **Không tìm thấy checkpoint nào đúng embodiment của mình** (14 khớp tay + 40 khớp bàn tay) trên Hugging Face và trong 7 repo đã xem.
- Gần nhất về **bàn tay và thao tác**: HandsOn (hai tay Wuji, nhưng tay máy là ROKAE AR5).
- Gần nhất về **tay máy**: checkpoint chính hãng của Enactic cho OpenArm 2.0, nhưng dùng kẹp nên action chỉ 16 chiều.
- Muốn có policy chạy được phải tự thu demo và fine-tune. Không gian hành động nên theo kiểu **pose lòng bàn tay + 20 góc ngón mỗi bên** (giống HandsOn), vì phần này ít phụ thuộc loại tay máy hơn góc khớp.

## Checkpoint

| Checkpoint | Embodiment | State / action | Camera | Dùng thẳng được? |
|---|---|---|---|---|
| `enactic/act-openarm-2-cell-pick_up_cube_mujoco` (ACT) | OpenArm 2.0 Cell + kẹp | 16 / 16 (phải trước, trái sau) | 5: ceiling, head_left/right, wrist_left/right | Không: thiếu 38 chiều, khác ngàm tay |
| `enactic/GR00T-N1.7-openarm-2-cell-pillow` | như trên | 16 / 16, 32 bước ở 30 Hz | 2 wrist bắt buộc, ceiling và head tuỳ chọn | Không. Làm mẫu khai báo embodiment GR00T; backbone Cosmos-Reason2-2B phải xin quyền |
| `Cyan666/HandsOn-Checkpoints` (π0.5, DM0.5, HY, LingBot, OpenWAM, FastWAM, Motus, Spatial Forcing) | ROKAE AR5 ×2 + **Wuji Hand 1** ×2 | 52 / 52: (xyz + rotvec + 20 ngón) × 2, phải trước | front 854×480, 2 wrist 848×480 | Không thẳng. Là điểm khởi đầu fine-tune hợp lý nhất |
| SmolVLA / GR00T / π0.5 của cộng đồng cho OpenArm | OpenArm + kẹp | theo kẹp | khác nhau | Không; nguồn gốc và chất lượng chưa kiểm chứng |

## Dataset

| Dataset | Nội dung | Ghi chú |
|---|---|---|
| `Cyan666/HandsOn-Datasets` (chính) | 18.000 episode, 6,05 triệu frame, 30 Hz, LeRobot v2.1, 3 camera | Wuji Hand **1**; phải dùng `action_valid_mask` |
| `…/newton_wuji2` | 10.000 quỹ đạo thô, 191 GB, 50 task | **Wuji Hand 2** nhưng là Zarr thô, chưa render, chưa chia train/val; tải được theo từng task |
| `enactic/openarm-2-cell-pick_up_cube_mujoco-lerobot` | 30 episode, 5.405 frame, LeRobot v3.0 | OpenArm 2.0 + kẹp; tốt để thử pipeline |

## Tương thích với từng họ policy

| Policy | Việc phải làm để dùng 54 chiều |
|---|---|
| ACT, Diffusion Policy | Train từ đầu; chỉ cần đổi kích thước state/action. **Nên làm baseline đầu tiên** |
| SmolVLA | Kiểm tra giới hạn đệm `max_state_dim`/`max_action_dim` (mặc định của LeRobot là 32, nhỏ hơn 54 và 52) → phải nới và train lại lớp chiếu |
| GR00T N1.x | Khai báo embodiment mới và modality config; tham khảo fork `enactic/Isaac-GR00T` |
| π0.5 | HandsOn đã có bản sửa cho 52 chiều (`repos/HandsOn/openpi`) → tái sử dụng |

## Thu dữ liệu

| Cách | Đánh giá |
|---|---|
| Scripted expert | Khả thi cho gắp-nhấc đơn giản; `openarm_wuji/scripts/smoke_tests.py` (`grasp_lift`) là khung khởi đầu. Kết quả thật xem SETUP.md |
| RL expert | Khả thi cho từng kỹ năng; 54 chiều nên giảm về synergy ngón. Lift/handover của `openarm_isaac_lab` cho sẵn reward mẫu |
| Isaac Lab Mimic | Cần vài demo gốc có chia subtask và env kiểu Mimic (chưa viết). Nội suy pose cổ tay được, ngón tay thì phát lại |
| Teleop Quest 3 + Wuji Glove | Nguồn tốt nhất cho thao tác khéo. Có sẵn `dora-openarm-vr` (Enactic) và `wuji-retargeting`, `wuji-sdk` (Wuji). Chưa thử, cần phần cứng |

HandsOn chạy trên Isaac Sim 5.1.0 + Lab 2.3.2, trùng env `.venv`; nhưng trên server này driver 595 làm hỏng render 5.1, nên **chưa chạy được đánh giá có ảnh** tới khi có driver 580.

## Đề xuất thứ tự

1. Đo ngàm cổ tay và camera thật, cập nhật `config/mount.yaml`, `config/cameras.yaml`.
2. Định nghĩa 1–2 task có kiểm tra thành công; thu 50–100 demo (scripted hoặc teleop), lưu LeRobot.
3. Train ACT làm mốc; sau đó fine-tune π0.5 từ HandsOn với cùng quy ước 52 chiều.
4. Chỉ tải `newton_wuji2` theo từng task khi cần dữ liệu ngón tay Wuji 2.
