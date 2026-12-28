# Dual arm: OpenArm 2.0 ×2 + Wuji Hand 2.2 ×2 trên Isaac Lab

Mỗi người làm việc trong **bản clone riêng**. Môi trường, repo bên thứ ba và checkpoint dùng chung một bản, chỉ đọc.

## Bắt đầu (server đã có runtime chung)

```bash
git clone <url> dual_arm && cd dual_arm
./join.sh /duong/dan/runtime     # bỏ trống = /mnt/HDD1/dualarm/runtime/v1
./run.sh smoke openarm_wuji/scripts/smoke_isaacsim.py
```

Lần chạy camera đầu tiên có thể mất vài phút để biên dịch shader. Cách chạy, giao diện điều khiển và kết quả đo: [SETUP.md](SETUP.md).

## Cái gì nằm ở đâu

| | Đường dẫn | |
|---|---|---|
| Trong git | `openarm_wuji/`, `policies/*.py`, `*.sh`, tài liệu | sửa qua branch |
| Dùng chung, **không sửa** | `.venv*`, `repos/`, `policies/groot_*` | symlink do `join.sh` tạo |
| Riêng từng người | `outputs/`, `logs/`, `.cache/`, `env.local`, asset URDF/USD | không vào git |

Cần thêm gói Python hoặc đổi phiên bản: báo người quản lý runtime dựng bản mới (`v2`), không cài vào venv chung.

## Quy ước

- Mỗi việc một branch; trước khi merge vào `main`, chạy suite `joint` và `ik` (lệnh trong [SETUP.md](SETUP.md)).
- `openarm_wuji/config/mount.yaml` và `cameras.yaml` ảnh hưởng mọi kết quả: cần người khác review.
- Đổi `mount.yaml` hoặc pull về bản mới của nó: `rm -f .done/asset && ./setup.sh asset`.
- GPU: `run.sh` chọn GPU còn nhiều VRAM nhất. Xem `nvidia-smi` trước, báo nhóm, rồi đặt `GPU=0` hoặc `GPU=1`.
- Checkpoint đã chia sẻ thì không ghi đè; bản mới dùng tên mới.
- Cổng và khoá của GR00T server lấy từ `env.local`, mỗi người một giá trị. Không chia sẻ file này.

## Dành cho người quản lý runtime

Runtime là một bản clone đã cài đầy đủ, không dùng để phát triển:

```bash
sudo install -d -o $USER -g dualarm -m 2750 /mnt/HDD1/dualarm    # admin tạo nhóm dualarm trước
git clone <url> /mnt/HDD1/dualarm/runtime/v1 && cd /mnt/HDD1/dualarm/runtime/v1
./setup.sh            # cần khoảng 80 GB nếu chưa có cache uv
./setup.sh groot      # tuỳ chọn: env và checkpoint GR00T
chmod -R g-w,o-w .    # thành viên chỉ đọc
```

Dựng tại chỗ, không `mv` hay copy từ nơi khác: venv chứa đường dẫn tuyệt đối. Nâng cấp thì dựng `v2`, giữ `v1` tới khi mọi người chuyển xong.

Dựng trên server chưa có gì: clone rồi chạy `./setup.sh`, không cần `join.sh`.
