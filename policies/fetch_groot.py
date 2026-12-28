"""Tải checkpoint, lấy riêng file thống kê giải mã (4 MB cuối gói DexJoCo-X, không tải 5,2 GB) và tạo thư mục chạy dùng processor Qwen công khai."""
import hashlib, json, os, urllib.request
from huggingface_hub import snapshot_download
R = os.path.dirname(os.path.abspath(__file__)); S, D = R + "/groot_dexjocox", R + "/groot_run"
snapshot_download("CSI-Dex/groot-n17-dexjoco-x-bimanual3task-7hand-60k", revision="8e5ffe5233e68b6954b6316787fee8ee02a80396", local_dir=S)
if not os.path.exists(S + "/wuji_train_stats.json"):
    q = urllib.request.Request("https://huggingface.co/datasets/darenrenjian/DexJoCo-X/resolve/main/training_v1/DexJoCo-X_training-v1.tar", headers={"Range": "bytes=-4000000"})
    b = urllib.request.urlopen(q, timeout=120).read(); i = b.rfind(b"prepared/lerobot_final_v3_train_stats.json"); j = b.find(b"{", i); x = b[j:j + 2575197]
    assert hashlib.sha256(x).hexdigest() == "df9603dd471db723fdffa9dd419e46b64cc1e3f79f5c57239e3aa79ba77849e3"
    json.dump({k: v for k, v in json.loads(x)["groups"].items() if k.endswith("/wuji")}, open(S + "/wuji_train_stats.json", "w"))
os.makedirs(D, exist_ok=True)
for f in os.listdir(S):
    if f.startswith("."): continue
    if f in ("config.json", "processor_config.json"): open(f"{D}/{f}", "w").write(open(f"{S}/{f}").read().replace("nvidia/Cosmos-Reason2-2B", "Qwen/Qwen3-VL-2B-Instruct"))
    elif not os.path.lexists(f"{D}/{f}"): os.symlink(f"{S}/{f}", f"{D}/{f}")
print("RESULT fetch_groot OK")
