"""EXP08, inference only. A single model and one input batch on the GPU per trial."""
import gc
import statistics
import numpy as np
from common import torch, RUNS, dump, rows_to_csv, load_pt, probe, read
from models import build, fingerprint
from train import CORE, check_saved, compare_students, log


@torch.inference_mode()
def measure(folder, result, batch_size, warmup, repeats):
    # No other model or dataset allocations are retained on GPU by this function.
    gc.collect()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    model = build(result["config"])
    model.load_state_dict(load_pt(folder / "weights.pt"))
    if fingerprint(model) != result["model_sha256"]:
        raise RuntimeError("Model hash changed")
    model.cuda().eval()
    torch.manual_seed(42)
    x = torch.rand(batch_size, 784, device="cuda", dtype=torch.float32)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(repeats)]
    torch.cuda.reset_peak_memory_stats()
    for start, end in pairs:
        start.record()
        model(x)
        end.record()
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in pairs]
    peak = torch.cuda.max_memory_allocated()
    size = sum(p.numel()*p.element_size() for p in model.parameters())
    return dict(model=result["key"], parameters=sum(p.numel() for p in model.parameters()),
                weight_bytes=size, weight_mib=size/2**20, batch_size=batch_size, precision="FP32",
                mean_ms=statistics.mean(times), median_ms=statistics.median(times),
                p95_ms=float(np.percentile(times, 95)), sd_ms=statistics.stdev(times),
                peak_allocated_mib=peak/2**20, baseline_mib=baseline/2**20,
                peak_increment_mib=(peak-baseline)/2**20), times


def benchmark(seed, root=RUNS, repeats=500, warmup=100, batch_size=256):
    parent = root/f"seed{seed}"
    out = parent/"EXP08"
    info = probe()
    results = [check_saved(parent / exp) for exp in CORE]
    compare_students(*results[1:])
    if results[0]["model_sha256"] != results[2]["config"]["teacher_sha256"]:
        raise RuntimeError("Wrong teacher")
    cfg = dict(weights=[r["model_sha256"] for r in results], batch_size=batch_size, repeats=repeats,
               warmup=warmup, dtype="FP32", gpu=info["gpu"], driver=info["driver"], torch=info["torch"])
    if (out/"result.json").exists():
        if read(out/"result.json")["config"] != cfg:
            raise ValueError("EXP08 設定不同，保留既有結果")
        log(root, "SKIP EXP08 completed")
        return
    rows, samples = [], {}
    for result in results:
        name = result["key"]
        row, samples[name] = measure(parent/name, result, batch_size, warmup, repeats)
        rows.append(row)
    if rows[1]["parameters"] != rows[2]["parameters"]:
        raise RuntimeError("Different student parameter counts")
    rows_to_csv(out/"performance.csv", rows)
    dump(out/"result.json", dict(config=cfg, environment=info, rows=rows, samples_ms=samples))
    log(root, f"DONE EXP08 {out}")
