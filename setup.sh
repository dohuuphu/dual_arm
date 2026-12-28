#!/usr/bin/env bash
# OpenArm 2.0 x2 + Wuji Hand 2.2 x2 trên Isaac Sim — MỘT file để dựng trên server mới.
#   Server mới: git clone repo này trên ổ còn >= 80 GB rồi chạy ./setup.sh (đã có runtime chung thì dùng ./join.sh)
#   Một bước:   ./setup.sh <unpack|repos|venv|isaacsim|isaaclab|isaac6|asset|check|test|groot>
#   Không có git: ./setup.sh pack tạo setup_standalone.sh, một file nhúng sẵn toàn bộ mã (không commit file này).
#   groot: thêm env + checkpoint GR00T cho policies/ (không nằm trong lệnh mặc định).
#   Chạy nền, không chết theo session: systemd-run --user --unit=dualarm-setup --working-directory=$PWD $PWD/setup.sh
# Hai env: .venv6 = Isaac Sim 6.2 + Lab 3.0, Python 3.12 (CHÍNH: robot ghép, camera); .venv = 5.1.0 + 2.3.2, Python 3.11 (RL của Wuji, HandsOn).
# Chạy lại an toàn: bước xong được đánh dấu trong .done/ (xoá file đánh dấu để làm lại).
# Cần sẵn: uv, git, git-lfs, driver NVIDIA >= 580.65.06, glibc >= 2.35, GPU có nhân RT. Không cần sudo/docker/ROS.
#
# ============================ ISSUES (triệu chứng -> nguyên nhân -> cách xử lý) ============================
# I01 Ổ / gần đầy -> uv/pip/Kit mặc định ghi vào ~/.cache và /tmp -> env.sh trỏ cache, TMPDIR vào thư mục này.
# I02 openarm_isaac_lab bản mới cần Isaac Sim 6.2 + Isaac Lab 3.0 + Python 3.12, wuji-isaaclab cần 5.1.0 + 2.3.2
#     + Python 3.11 -> không chung env được. Chọn 5.1.0/2.3.2; reach OpenArm lấy từ isaaclab_tasks 2.3.2 (robot 1.0),
#     robot 2.0 dựng từ openarm_description.
# I03 Clone HandsOn (2.8 GB) quá hạn giữa chừng, "checkout failed" -> index rỗng, thư mục nhìn như trống;
#     sửa bằng `git reset --hard HEAD` (do_repos tự làm).
# I04 rsl-rl: isaaclab_rl 2.3.2 ghim 3.1.2, wuji-isaaclab cần 5.4.2 -> override 5.4.2 (theo pixi.toml của Wuji).
#     Hệ quả: task gốc của Lab 2.3.2 (Isaac-Reach-OpenArm-*) train bằng rsl_rl báo KeyError 'actor' -> dùng .venv6 hoặc skrl.
# I05 flatdict 4.0.1 build cần pkg_resources, setuptools mới đã bỏ -> build-constraint setuptools<81.
# I06 RTX PRO 6000 Blackwell (sm_120) cần torch cu128 -> index cu128 + unsafe-best-match.
# I07 uv: "isaaclab and isaacsim==5.1.0.0 are incompatible": isaaclab ghim starlette 0.49.1, isaacsim-kernel (fastapi 0.115.7)
#     cần <0.46 -> override starlette 0.45.3 (chỉ dùng cho livestream). numpy 1.26.0, typing-extensions 4.12.2 theo Isaac Sim.
# I08 PhysX gán 1 kg cho link URDF không có khối lượng (link7, *_tip, *_mount_point) -> build_urdf.py gộp pat nối vào
#     link7, bỏ khung rỗng và lưu offset trong build_info.json["frames"].
# I10 Isaac Sim 5.1.0 sập trong librtx.scenedb.plugin.so khi bật camera/GUI -> driver 595.x không hợp với 5.1 (NVIDIA xác nhận:
#     github.com/isaac-sim/IsaacSim/issues/706, 677). Không camera (--headless) vẫn chạy. Cách xử lý: hạ driver 580 (cần sudo)
#     hoặc dùng Isaac Sim 6.x -> chọn thêm .venv6. Server mới có driver 580 thì 5.1 dùng được cả camera.
# I11 Isaac Sim 6.2 lần đầu bật camera mất ~3 phút (biên dịch shader), không phải treo.
# I12 Segfault lúc khởi động, stack có blas_thread_shutdown_ + fork + omni.platforminfo -> Kit fork khi OpenBLAS đa luồng
#     -> OPENBLAS_NUM_THREADS=1 (đã có trong env.sh).
# I13 Đổi API ở Isaac Lab 3.0: quaternion xyzw (2.x là wxyz); dữ liệu asset là warp array, lấy tensor bằng `.torch`;
#     mdp.image -> mdp.image_rgb; UrdfConverter ghi ra <tên>/<tên>.usda và link lồng nhau dưới /Geometry (xem usd/bodies.json);
#     train: scripts/reinforcement_learning/train.py --rl_library rsl_rl ... physics=isaacsim_physx.
# I14 PhysX chỉ bỏ va chạm cha-con trực tiếp, MuJoCo gộp link nối cứng trước -> đệm cảm biến đầu ngón đẩy đốt giữa
#     (r_thumb_ip lệch 0.26 rad khi đứng yên) -> build_urdf.py loại cặp theo nhóm hàn cứng.
# I15 URDF importer 6.2 không ghi đè: tạo openarm_wuji_1/, env âm thầm dùng asset cũ -> convert_usd.py xoá usd/ trước.
# I16 Nhiều env: robot ở env khác 0 bị neo lệch (đo được 12.7 m), gắp 0%, cảnh báo "Cloning joints .../root_joint without a body rel"
#     -> UrdfConverter(fix_base=True) đặt body0 = prim robot. Dùng fix_base=False lúc convert + fix_root_link=True lúc spawn.
#     Test 1 env không thấy lỗi này; chạy tests/test_multi_env.py sau mỗi lần đổi asset.
# I17 fix_root_link báo "Failed to remove ...newton:selfCollisionEnabled" -> thuộc tính nằm ở layer USD tham chiếu
#     -> convert_usd.py gỡ NewtonArticulationRootAPI khỏi asset, Lab tự gắn lại khi spawn.
# I18 play.py --video thiếu moviepy -> cài moviepy 1.0.3 (bước isaac6 đã có).
# I19 Test in PASS nhưng unit báo failed/timeout và chậm thêm 90 s -> tiến trình con omni.telemetry lờ SIGTERM
#     -> run.sh đặt KillSignal=SIGKILL.
# I20 systemd-run hiểu ./setup.sh theo thư mục đang gọi, không theo --working-directory -> luôn dùng đường dẫn tuyệt đối.
# I09 Sửa setup.sh khi nó đang chạy làm bash đọc sai -> ghi file mới rồi mv đè.
# ===========================================================================================================
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$ROOT"
mkdir -p repos logs .done .cache/{uv,tmp,python,xdg,hf}
unpack_payload(){ sed '1,/^__PAYLOAD__$/d' "$ROOT/$(basename "${BASH_SOURCE[0]}")" | base64 -d | tar xz --skip-old-files; }
[ -e env.sh ] || unpack_payload
source env.sh
PY="$ROOT/.venv/bin/python"
log(){ echo "$(date '+%F %T') [setup] $*" | tee -a STATUS.log; }

REPOS="
enactic/openarm_description 1717c4fa8948cb8156fb1eea48307f5634a269e2
enactic/openarm_isaac_lab cec6b0e17b2be6eebc65bd7063b99c5ba192e87b
wuji-technology/wuji-description 21af8a041ede95e8e8c9993db85a2dd7c4646e72
wuji-technology/wuji-isaaclab be53b712352fd1a4e250ce2b62a4788301e1bed3
wuji-technology/isaaclab-sim 67c8a36743ef12e341b9c814126aafbbd1167ac8
wuji-technology/wuji-sim af850cabfcd1b4e84b259d8930783c992263607a
apolloil/openarm-vla-rl-deployment 54f27ed5d97038d6ee732a5f6f4808e344594595
isaac-sim/IsaacLab 37ddf626871758333d6ed89cf64ad702aef127d0
isaac-sim/IsaacLab e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4 IsaacLab3
TsinghuaC3I/HandsOn 329ff1983d6fd7fd0476430af702e6bcaafc563b
dexjoco-x/DexJoCo-X-public 63e748c3a1742e59294ed413d5d15f8109eb8b3b DexJoCo-X
NVIDIA/Isaac-GR00T 83485ee431d67abd90f3d7032e917df368bef05f
"
do_repos(){
  export GIT_LFS_SKIP_SMUDGE=1
  while read -r r sha name; do [ -n "$r" ] || continue
    d="repos/${name:-$(basename "$r")}"
    [ -d "$d/.git" ] || { git init -q "$d"; git -C "$d" remote add origin "https://github.com/$r"; }
    if [ "$sha" = HEAD ]; then git -C "$d" rev-parse -q --verify HEAD >/dev/null || { git -C "$d" fetch -q --depth 1 origin HEAD; git -C "$d" checkout -q FETCH_HEAD; }
      [ -n "$(git -C "$d" ls-files | head -1)" ] && [ -z "$(git -C "$d" ls-files -d | head -1)" ] || git -C "$d" reset -q --hard HEAD
    elif [ "$(git -C "$d" rev-parse -q --verify HEAD || true)" != "$sha" ]; then git -C "$d" fetch -q --depth 1 origin "$sha"; git -C "$d" checkout -q "$sha"; fi
    [ -n "$(git -C "$d" ls-files | head -1)" ] || git -C "$d" reset -q --hard HEAD
    echo "$r $(git -C "$d" rev-parse HEAD)"
  done <<<"$REPOS"
  git -C repos/wuji-isaaclab submodule update --init --depth 1
}
do_venv(){ [ -x "$PY" ] || uv venv --python 3.11 --seed .venv; }
pins(){ printf '%s\n' gymnasium==1.2.1 transformers==4.57.6 rsl-rl-lib==5.4.2 warp-lang==1.8.1 starlette==0.45.3 numpy==1.26.0 typing-extensions==4.12.2 > .cache/overrides.txt; echo 'setuptools<81' > .cache/build.txt; }
pipi(){ pins; uv pip install --python "$PY" --override .cache/overrides.txt --build-constraint .cache/build.txt \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match "$@"; }
do_isaacsim(){ pipi 'isaacsim[all,extscache]==5.1.0' torch==2.7.0 torchvision==0.22.0 'setuptools<81'; }
do_isaaclab(){ L=repos/IsaacLab/source
  pipi 'isaacsim[all,extscache]==5.1.0' torch==2.7.0 torchvision==0.22.0 -e $L/isaaclab -e $L/isaaclab_assets -e $L/isaaclab_contrib \
    -e $L/isaaclab_tasks -e "$L/isaaclab_rl[rsl-rl,skrl]" -e $L/isaaclab_mimic -e repos/wuji-isaaclab xacro pyyaml trimesh yourdfpy 'imageio[ffmpeg]'; }
do_isaac6(){ ( cd repos/IsaacLab3 && UV_PROJECT_ENVIRONMENT="$ROOT/.venv6" uv sync --frozen --python 3.12 --extra isaacsim )
  uv pip install --python .venv6/bin/python --no-deps -e repos/openarm_isaac_lab
  [ ! -d openarm_wuji ] || uv pip install --python .venv6/bin/python --no-deps -e openarm_wuji
  uv pip install --python .venv6/bin/python xacro 'imageio[ffmpeg]' 'moviepy>=1.0.3,<2.0.0.dev0'; }
do_unpack(){ [ -d openarm_wuji ] && [ -e run.sh ] || unpack_payload; }
pack(){ local o=setup_standalone.sh; sed '/^__PAYLOAD__$/q' setup.sh > $o.new
  tar cz --exclude=__pycache__ --exclude='*.egg-info' --exclude=assets/urdf --exclude=assets/usd openarm_wuji run.sh env.sh join.sh README.md SETUP.md policies/*.py | base64 >> $o.new
  chmod +x $o.new; mv $o.new $o; echo "$o: $(du -h $o | cut -f1)"; }
do_test(){ .venv/bin/python openarm_wuji/tests/test_urdf.py; T=900 ./run.sh multi openarm_wuji/tests/test_multi_env.py
  T=3600 ./run.sh joint openarm_wuji/scripts/smoke_tests.py --suite joint; T=3600 ./run.sh ik openarm_wuji/scripts/smoke_tests.py --suite ik; }
do_asset(){ .venv6/bin/python openarm_wuji/scripts/build_urdf.py; ./run.sh convert openarm_wuji/scripts/convert_usd.py; }
GROOT_REV=8e5ffe5233e68b6954b6316787fee8ee02a80396
do_groot(){ [ -x .venv_mj/bin/python ] || uv venv -q --python 3.11 .venv_mj
  local mj; mj=$(grep -hoE "mujoco[-=]+[0-9.]+[0-9]" -r repos/DexJoCo-X/requirements repos/DexJoCo-X/simulator/pyproject.toml | grep -oE "[0-9.]+$" | sort -V | tail -1)
  uv pip install -q --python .venv_mj/bin/python "mujoco==$mj" numpy==1.26.4 PyOpenGL==3.1.10 gymnasium==1.0.0 dm-robotics-transformations==0.9.0 \
    opencv-python-headless==4.11.0.86 imageio==2.38.1 imageio-ffmpeg==0.6.0 pyyaml scipy pyarrow==19.0.1 pandas==2.3.3 threadpoolctl websockets msgpack
  ( cd repos/Isaac-GR00T && UV_PROJECT_ENVIRONMENT="$ROOT/.venv_groot" uv sync --frozen )
  local D=policies/groot_dexjocox W=policies/groot_run f
  .venv_groot/bin/python -c 'import sys;from huggingface_hub import snapshot_download as d;d("CSI-Dex/groot-n17-dexjoco-x-bimanual3task-7hand-60k",revision=sys.argv[1],local_dir=sys.argv[2])' "$GROOT_REV" "$D"
  # groot_run = checkpoint gốc, chỉ đổi backbone sang bản Qwen tải được không cần xin quyền
  mkdir -p $W; for f in $D/*; do ln -sfn "../groot_dexjocox/${f##*/}" "$W/${f##*/}"; done
  for f in config.json processor_config.json; do rm -f "$W/$f"; sed 's#nvidia/Cosmos-Reason2-2B#Qwen/Qwen3-VL-2B-Instruct#' "$D/$f" > "$W/$f"; done; }
do_check(){ "$PY" -c 'import torch,isaacsim,isaaclab;from importlib.metadata import version as v;print({k:v(k) for k in ("isaacsim","isaaclab","torch","rsl-rl-lib","warp-lang","numpy")},torch.cuda.is_available(),torch.cuda.get_arch_list()[-1])'; }
step(){ if [ "$1" != check ] && [ "$1" != test ] && [ -e ".done/$1" ]; then log "$1: đã xong, bỏ qua"; return; fi
  log "$1: bắt đầu"; "do_$1"; touch ".done/$1"; log "$1: OK"; }
[ "${1:-}" != pack ] || { pack; exit; }
trap 'log "LỖI ở dòng $LINENO (xem logs/)"' ERR
for s in ${*:-unpack repos venv isaacsim isaaclab isaac6 asset check}; do step "$s"; done
log "HOÀN TẤT: ${*:-tất cả}"
exit 0
__PAYLOAD__
