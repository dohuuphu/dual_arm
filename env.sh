# source file này trước khi chạy bất kỳ lệnh nào. Đường dẫn tính theo bản clone; cấu hình riêng để ở env.local.
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME CONDA_PREFIX
export DUALARM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$DUALARM_ROOT/.cache/uv" UV_PYTHON_INSTALL_DIR="$DUALARM_ROOT/.cache/python" TMPDIR="$DUALARM_ROOT/.cache/tmp"
export XDG_CACHE_HOME="$DUALARM_ROOT/.cache/xdg" HF_HOME="$DUALARM_ROOT/.cache/hf" UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=8
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1
# venv chung cài openarm_wuji trỏ vào thư mục runtime; PYTHONPATH đứng trước nên luôn dùng code của bản clone này
export PYTHONPATH="$DUALARM_ROOT/openarm_wuji/src"
export PATH="$DUALARM_ROOT/.venv/bin:$PATH"
export DUALARM_PORT=8765 DUALARM_AUTHKEY=dualarm   # cổng GR00T server; join.sh đặt giá trị riêng trong env.local
[ ! -f "$DUALARM_ROOT/env.local" ] || source "$DUALARM_ROOT/env.local"
