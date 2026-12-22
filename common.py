"""Local paths, atomic writes, device checks and reproducibility."""
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parent
TMP = ROOT / ".tmp"
TMP.mkdir(exist_ok=True)
os.environ["TMP"] = os.environ["TEMP"] = str(TMP)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["MPLCONFIGDIR"] = str(TMP / "matplotlib")
os.environ["CUDA_CACHE_PATH"] = str(TMP / "cuda")
import torch

RUNS = ROOT / "runs"
SMOKE = ROOT / "smoke"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    writer(tmp)
    # On Windows, a concurrent file reader may briefly prevent the rename.
    # Only retry the rename, never re-run the writer or an optimizer step.
    for attempt in range(31):
        try:
            tmp.replace(path)
            return
        except PermissionError as exc:
            if attempt == 30 or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(min(0.025 * 2**attempt, 1.0))


def write(path, body):
    atomic(path, lambda p: p.write_text(body, encoding="utf-8"))


def dump(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def rows_to_csv(path, rows):
    def save(p):
        with p.open("w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, save)


def save_pt(path, obj):
    atomic(path, lambda p: torch.save(obj, p))


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("本機 CUDA 無法使用，已停止。請檢查 nvidia-smi 與 .venv 中的 PyTorch CUDA 版本。")
    torch.cuda.set_device(0)
    expected_device = os.environ.get("MNIST_EXPECT_GPU")
    if expected_device and expected_device not in torch.cuda.get_device_name(0):
        raise RuntimeError("cuda:0 does not match MNIST_EXPECT_GPU")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)


def probe():
    require_cuda()
    x = torch.tensor([[1., 2.], [3., 4.]], device="cuda", requires_grad=True)
    y = x @ torch.tensor([[2.], [3.]], device="cuda")
    y.square().sum().backward()
    torch.cuda.synchronize()
    if y.tolist() != [[8.], [18.]] or x.grad.tolist() != [[32., 48.], [72., 108.]]:
        raise RuntimeError("CUDA 反向傳播驗證失敗")
    props = torch.cuda.get_device_properties(0)
    info = dict(time=now(), windows=platform.platform(), python=sys.version,
                torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), cuda_available=torch.cuda.is_available(),
                device="cuda:0", gpu=props.name, capability=list(torch.cuda.get_device_capability()),
                total_mib=props.total_memory / 2**20, free_mib=torch.cuda.mem_get_info()[0] / 2**20,
                driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                               "--format=csv,noheader"], text=True).strip(),
                packages={n: importlib.metadata.version(n) for n in ("numpy", "matplotlib", "pip")},
                output=y.tolist(), gradient=x.grad.tolist(), backward_ok=True)
    return info


if __name__ == "__main__":
    info = probe()
    print(json.dumps(info, indent=2))
    dump(LOGS / "cuda_check.json", info)
