#!/usr/bin/env bash
# Biến bản clone này thành workspace riêng, dùng chung runtime (venv, repos, checkpoint) chỉ đọc.
#   git clone <url> dual_arm && cd dual_arm && ./join.sh [thư mục runtime]
# Runtime = một bản clone đã chạy ./setup.sh. Mặc định: $DUALARM_SHARED, rồi /mnt/HDD1/dualarm/runtime/v1.
# Chạy lại an toàn: chỉ thay symlink; không đụng code, outputs, env.local; asset đã có thì giữ (REFRESH_ASSET=1 để chép lại).
set -Eeuo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; cd "$R"
die(){ echo "LỖI: $*" >&2; exit 1; }
case "${1:-}" in -h|--help) sed -n '2,5s/^# \{0,1\}//p' "$0"; exit;; esac
S="${1:-${DUALARM_SHARED:-/mnt/HDD1/dualarm/runtime/v1}}"

# 1. Kiểm tra trước, chưa ghi gì
case "$R" in *' '*) die "đường dẫn workspace có dấu cách, Isaac Sim không nhận: $R";; esac
[ -d "$S" ] && [ -x "$S" ] || die "không vào được runtime '$S'. Kiểm tra đường dẫn, hoặc nhờ chủ runtime cấp quyền (xem README.md)."
S="$(cd "$S" && pwd -P)"
[ "$S" != "$R" ] || die "đây chính là thư mục runtime; hãy clone ra chỗ khác rồi chạy join.sh ở đó."
case "$R/" in "$S"/*) die "workspace không được nằm trong runtime.";; esac
"$S/.venv6/bin/python" -c '' 2>/dev/null || die "không chạy được $S/.venv6/bin/python (thiếu quyền đọc, hoặc runtime chưa chạy setup.sh)."
[ -r "$S/repos/IsaacLab3" ] || die "không đọc được $S/repos."
A=openarm_wuji/src/openarm_wuji/assets
[ -r "$S/$A/usd/bodies.json" ] || die "runtime chưa có asset robot (chạy ./setup.sh asset trong $S)."
LINKS=(.venv6 .venv .venv_groot .venv_mj repos policies/groot_dexjocox policies/groot_run)
for l in "${LINKS[@]}"; do [ -L "$l" ] || [ ! -e "$l" ] || die "$l là thư mục thật, không phải symlink; đây có vẻ là bản cài đầy đủ nên dừng lại."; done

# 2. Phần dùng chung: symlink
mkdir -p outputs logs .done .cache/{uv,tmp,python,xdg,kit,hf/hub}
for l in "${LINKS[@]}"; do
  if [ -r "$S/$l" ]; then ln -sfn "$S/$l" "$l"; echo "  dùng chung  $l"
  else [ ! -L "$l" ] || rm "$l"; echo "  bỏ qua      $l (runtime không có)"; fi
done
for m in "$S"/.cache/hf/hub/models--Qwen--*; do   # backbone của GR00T; không link cả .cache/hf vì có thể chứa token
  [ ! -r "$m" ] || [ -d ".cache/hf/hub/${m##*/}" ] && [ ! -L ".cache/hf/hub/${m##*/}" ] || ln -sfn "$m" ".cache/hf/hub/${m##*/}"
done

# 3. Phần riêng: asset (chép, vì sửa mount.yaml sẽ sinh lại), cổng và khoá GR00T server
if [ -n "${REFRESH_ASSET:-}" ] || [ ! -e "$A/usd/bodies.json" ]; then
  mkdir -p "$A"; rm -rf "$A/urdf" "$A/usd"; cp -r --no-preserve=mode "$S/$A/urdf" "$S/$A/usd" "$A/"; echo "  chép riêng  asset robot"
fi
cmp -s openarm_wuji/config/mount.yaml "$S/openarm_wuji/config/mount.yaml" || echo "  CHÚ Ý: mount.yaml khác bản runtime -> chạy: rm -f .done/asset && ./setup.sh asset"
for s in unpack repos venv isaacsim isaaclab isaac6 asset groot; do [ -e ".done/$s" ] || touch ".done/$s"; done  # để setup.sh không cài vào runtime chung
if [ ! -e env.local ]; then
  ( umask 077; printf 'export DUALARM_PORT=%d DUALARM_AUTHKEY=%s\n' $((20000 + $(id -u) % 10000)) "$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')" > env.local ); echo "  tạo riêng   env.local"
fi

# 4. Kiểm chứng: đúng code của mình, đọc được thư viện chung
( source env.sh; p="$(.venv6/bin/python -c 'import importlib.util as u; print(u.find_spec("openarm_wuji").origin)')"
  case "$p" in "$R"/*) echo "  code        $p";; *) die "Python đang lấy openarm_wuji từ $p, không phải bản clone này";; esac
  .venv6/bin/python -c 'import torch, isaaclab; print("  torch      ", torch.__version__, "| CUDA:", torch.cuda.is_available())' ) || die "kiểm chứng thất bại"
systemctl --user show-environment >/dev/null 2>&1 || echo "  CHÚ Ý: không có systemd user session, run.sh sẽ không chạy. Hãy đăng nhập bằng ssh trực tiếp thay vì su/sudo."
echo "XONG. Runtime: $S"
echo "Thử: ./run.sh smoke openarm_wuji/scripts/smoke_isaacsim.py    (lần đầu có thể mất vài phút để biên dịch shader)"
