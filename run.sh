#!/usr/bin/env bash
# ./run.sh <tên> <script.py> [args]  — chạy trong unit systemd dualarm-<tên>, giới hạn RAM, log ở logs/<tên>.log. Đợi xong rồi trả mã lỗi.
# V=.venv dùng Isaac Sim 5.1 (mặc định .venv6 = 6.2). BG=1 để chạy nền; GPU mặc định = GPU trống nhiều VRAM nhất.
R="$(cd "$(dirname "$0")" && pwd)"; cd "$R"; source env.sh; n=$1; shift
[ -n "${NODEV:-}" ] && DEV=() || DEV=(x)
# Workspace dùng venv chung (chỉ đọc): Kit mặc định ghi cache/log vào trong venv, nên chuyển về .cache/kit. Tắt cho script không dùng Isaac: NODEV=1.
KIT=(); [ -L "${V:-.venv6}" ] && [ -z "${NODEV:-}" ] && KIT=("--kit_args=--portable-root $R/.cache/kit")
mkdir -p logs .cache/tmp
G=${GPU:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)}
W=--wait; [ -n "${BG:-}" ] && W=
systemctl --user reset-failed "dualarm-$n" 2>/dev/null
E=(); for v in UV_CACHE_DIR TMPDIR XDG_CACHE_HOME HF_HOME OMNI_KIT_ACCEPT_EULA PYTHONUNBUFFERED OPENBLAS_NUM_THREADS PATH PYTHONPATH DUALARM_ROOT DUALARM_PORT DUALARM_AUTHKEY; do E+=(--setenv="$v=${!v}"); done
: > "logs/$n.log"
systemd-run --user -q $W --unit="dualarm-$n" -p MemoryMax=${MEM:-24G} -p MemorySwapMax=0 -p KillSignal=SIGKILL -p Nice=10 -p RuntimeMaxSec=${T:-3600} -p StandardOutput=append:$R/logs/$n.log -p StandardError=append:$R/logs/$n.log \
  "${E[@]}" --working-directory="$R" ${V:-.venv6}/bin/python "$@" ${DEV:+--device "cuda:$G"} "${KIT[@]}"
rc=$?; grep -aE '^RESULT|Traceback|^[A-Za-z.]*Error' "logs/$n.log" | tail -${L:-30}; [ $rc = 0 ] || echo "exit=$rc (logs/$n.log)"; exit $rc
