# Camera của GR00T N1.7 DexJoCo-X và bản dựng lại trong Isaac Lab

Nguồn: đọc trực tiếp từ mô hình MuJoCo đang chạy (`policies/extract_reference_cameras.py`), không chỉ từ file contract. Cấu hình **giống nhau ở cả 3 task hai tay**. Số đầy đủ: `outputs/camera_compare/reference_cameras.json`, `ours_cameras.json`.

## Thông số gốc (tay Wuji)

| | `front` | `wrist_right` | `wrist_left` |
|---|---|---|---|
| Tên trong MuJoCo | `back` | `handcam_rgb_right` | `handcam_rgb_left` |
| Độ phân giải | 256×256 | 256×256 | 256×256 |
| FOV dọc = ngang | 45° | 60° | 60° |
| fx = fy / cx = cy (px) | 309,02 / 128 | 221,70 / 128 | 221,70 / 128 |
| Gắn vào | thế giới | `attachment_right` (TCP) | `attachment_left` (TCP) |
| Vị trí (m) | (−1,30; 0; 2,20) | (−0,14; −0,03; 0,04) | (−0,14; −0,03; 0,04) |
| Hướng nhìn | (0,707; 0; −0,707): tới trước, chúc 45° | (0,866; 0; 0,5): dọc ngón, chúc 30° về phía lòng bàn tay | như bên phải |

- Khung TCP của họ: +X dọc ngón, +Z ra phía lòng bàn tay. Ngón cái ở −Y (tay phải) và +Y (tay trái).
- Mô hình pinhole, không méo. Hai camera cổ tay **không** đối xứng gương: cả hai cùng lệch −3 cm theo Y.

## Tiền xử lý ảnh

1. Sim render RGB 256×256, 20 Hz, chụp trước khi thực hiện action. Không xoay, không lật.
2. Lúc train: video H.264 yuv420p, crf 18. Lúc chạy: ảnh thô, không nén.
3. GR00T khi eval: cạnh ngắn về 256 → **crop giữa 95%** → phóng lại 256 (nội suy vùng); không letterbox. Crop ngẫu nhiên và đổi màu chỉ dùng lúc train.
4. Thứ tự view: `front`, `wrist_right`, `wrist_left`. Mỗi view 1 khung hình, không có lịch sử.

## Bản dựng trong Isaac

| Camera trong env | Vai trò | Sai lệch đo được so với gốc |
|---|---|---|
| `scene` | `front` | K 0 px, vị trí 0 mm, góc 0 rad |
| `wrist_right` | `wrist_right` | K 0 px, góc 0 rad, **dịch (+8; −3; 0) cm** |
| `wrist_left` | `wrist_left` | K 0 px, góc 0 rad, **dịch (+8; +9; 0) cm** |
| `head` | camera thứ 4, **chỉ để xem**, không gửi cho GR00T | – |

**Vì sao phải dịch camera cổ tay:** ở đúng vị trí gốc, camera nằm sát thân cổ tay OpenArm (to hơn Franka) nên bị che gần hết. Độ dịch được chọn bằng cách quét và so ảnh, sao cho thấy ngón cái ở mép trên như ảnh gốc. Bản đúng vị trí tuyệt đối nằm ở `cameras_dexjocox_exact.yaml`.

**Quy đổi thế giới:** `p_dexjocox = p_minh + (−0,70; 0; +0,564)`, để hai mặt bàn trùng độ cao. TCP được khớp theo gốc 4 ngón của hai đời Wuji Hand, sai ≤ 4 mm.

**Còn khác, chưa sửa:** nền và sàn, ánh sáng, vật thể, hình dáng tay máy; thân OpenArm che một phần `front`.

## Chạy lại

```bash
NODEV=1 V=.venv_mj ./run.sh refcam policies/extract_reference_cameras.py
.venv/bin/python openarm_wuji/scripts/make_dexjocox_cameras.py
./run.sh camcmp openarm_wuji/scripts/zeroshot_groot.py --compare
.venv_mj/bin/python policies/make_comparison.py     # ảnh ở outputs/camera_compare/side_by_side*.png
```
Chọn profile cho env: `OPENARM_WUJI_CAMERAS=cameras_dexjocox.yaml`. Không đặt thì env dùng `cameras.yaml` như cũ.
