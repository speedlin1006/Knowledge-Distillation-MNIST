"""以 Python 標準庫核對 results/ 的八份 CSV。執行 python check_results.py 即可。"""

import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = (42, 43, 44)
SUPPORT = (980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009)
N = sum(SUPPORT)
CORE = {"EXP01": ("教師", 67), "EXP02": ("一般學生", 146), "EXP03": ("蒸餾學生", 74)}
GRID = {(w, t): "EXP03" if (w, t) == (800, 20) else f"GRID_w{w}_T{t}"
        for w, t in product((30, 100, 300, 500, 800), (1, 2, 4, 8, 10, 20, 40))}
SPECIAL = {"EXP05": 53869, "EXP06": 12116}
# 論文第 3 節只給 EXP06 的四捨五入錯誤率，不能反推精確張數。
PAPER = {
    ("EXP05", "raw"): (206, 2.06, 100 * 877 / 1010),
    ("EXP05", "adjusted"): (109, 1.09, 100 * 996 / 1010),
    ("EXP06", "raw"): ("", 47.3, ""),
    ("EXP06", "adjusted"): ("", 13.2, ""),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def table(name, *keys):
    """按欄位索引，避免重複或缺少的列被平均值掩蓋。"""
    rows = {}
    with (RESULTS / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        for number, row in enumerate(csv.DictReader(f), 2):
            row["_source"] = f"{name}.csv 第 {number} 列"
            check(None not in row and None not in row.values(), f"{row['_source']} 欄數有誤")
            index = tuple(int(row[k]) if row[k].isdigit() else row[k] for k in keys)
            check(index not in rows, f"{row['_source']} 重複記錄 {index}")
            rows[index] = row
    return rows


def verify(row, **expected):
    for key, value in expected.items():
        actual = row[key]
        ok = (actual == value if isinstance(value, str)
              else math.isclose(float(actual), value, rel_tol=1e-12, abs_tol=1e-9))
        check(ok, f"{row['_source']} 的 {key} 應為 {value}，讀到 {actual}")


def summary(row, field, values):
    verify(row, **{f"mean_{field}": mean(values), f"sample_sd_{field}": stdev(values)})


def classification(row, errors):
    summary(row, "errors", errors)
    summary(row, "accuracy_pct", [100 * (N - e) / N for e in errors])


def rebuild():
    # 每個模型的原始結果計一次。固定偏置只新增評估，並未多訓練模型。
    data = table("per_digit", "seed", "key", "mode", "true_digit")
    models = set(CORE) | set(GRID.values()) | set(SPECIAL)
    runs = set(product(SEEDS, models, ("raw",)))
    evaluations = runs | set(product(SEEDS, SPECIAL, ("adjusted",)))
    check((len(runs), len(evaluations), len(data)) == (117, 123, 1230), "模型或逐類評估筆數有誤")
    errors, correct3 = {}, {}
    for run in sorted(evaluations):
        errors[run] = 0
        for digit, n in enumerate(SUPPORT):
            row = data[(*run, digit)]
            counts = [int(row[f"pred_{d}"]) for d in range(10)]
            check(min(counts) >= 0 and sum(counts) == n, f"{row['_source']} 混淆矩陣計數有誤")
            hits = counts[digit]
            verify(row, n=n, errors=n - hits, recall_pct=100 * hits / n)
            errors[run] += n - hits
            if digit == 3:
                correct3[run] = hits
    print(f"逐類混淆矩陣涵蓋 {len(runs)} 個模型、{len(evaluations)} 次評估，每次 {N:,} 張。")
    return errors, correct3


def core_and_pairs(errors):
    core = table("core_summary", "key")
    pairs = table("pairs", "seed")
    totals = table("paired_summary")
    check((len(core), len(pairs), len(totals)) == (3, 3, 1), "核心或配對筆數有誤")
    for key, (label, paper) in CORE.items():
        row = core[key,]
        values = [errors[s, key, "raw"] for s in SEEDS]
        verify(row, paper_errors=paper)
        classification(row, values)
        print(f"  {label}平均錯 {mean(values):.2f} 張，論文錯 {paper} 張。")

    gains, drops, changes = [], [], []
    for s in SEEDS:
        row = pairs[s,]
        teacher, base, kd = (errors[s, k, "raw"] for k in CORE)
        # 公開的彙整表能核對配對總數和兩模型的錯誤數，不能重建每張影像的預測。
        fields = ("fixed", "newly_wrong", "both_wrong", "both_correct")
        fixed, new, wrong, right = (int(row[k]) for k in fields)
        check(min(fixed, new, wrong, right) >= 0 and fixed + new + wrong + right == N
              and fixed + wrong == base and new + wrong == kd, f"種子 {s} 的配對計數有誤")
        gains.append(100 * (base - kd) / N)
        changes.append(kd - base)
        drops.append(100 * (base - kd) / base)
        verify(row, teacher_errors=teacher, baseline_errors=base, distilled_errors=kd,
               baseline_pct=100 * (N - base) / N, distilled_pct=100 * (N - kd) / N,
               delta_pp=gains[-1], delta_errors=changes[-1], relative_error_drop_pct=drops[-1])
        print(f"  種子 {s}　一般學生錯 {base} 張，蒸餾學生錯 {kd} 張，正確率 {gains[-1]:+.2f} 個百分點。")
    verify(totals[()], n=len(SEEDS))
    summary(totals[()], "delta_pp", gains)
    summary(totals[()], "delta_errors", changes)
    summary(totals[()], "relative_error_drop_pct", drops)
    print(f"平均正確率差 {mean(gains):+.3f} 個百分點，樣本標準差 {stdev(gains):.3f} 個百分點。")


def grid_and_subsets(errors, correct3):
    cells = table("grid_cells", "width", "temperature")
    check(len(cells) == len(GRID), "寬度與溫度組合應有 35 格")
    for index, key in GRID.items():
        by_seed = {f"errors_seed{s}": errors[s, key, "raw"] for s in SEEDS}
        verify(cells[index], n=len(SEEDS), **by_seed)
        classification(cells[index], list(by_seed.values()))
    print(f"溫度實驗共 {len(cells)} 格、{len(cells) * len(SEEDS)} 筆，含三筆核心蒸餾結果。")

    rows = table("special", "seed", "key", "mode")
    totals = table("special_summary", "key", "mode")
    check((len(rows), len(totals)) == (12, 4), "特殊組筆數有誤")
    for key, train_n in SPECIAL.items():
        for mode, label in (("raw", "校正前"), ("adjusted", "校正後")):
            total = totals[key, mode]
            count, pct, recall = PAPER[key, mode]
            reference = dict(paper_errors=count, paper_error_pct=pct, paper_recall_3_pct=recall)
            verify(total, **reference)
            exp_errors, recalls = [], []
            for seed in SEEDS:
                run = seed, key, mode
                e, hits = errors[run], correct3[run]
                exp_errors.append(e)
                recalls.append(100 * hits / SUPPORT[3])
                verify(rows[run], train_n=train_n, test_n=N, local_errors=e,
                       local_error_pct=100 * e / N, accuracy_pct=100 * (N - e) / N,
                       n_3=SUPPORT[3], correct_3=hits, local_recall_3_pct=recalls[-1], **reference)
            summary(total, "local_errors", exp_errors)
            summary(total, "local_error_pct", [100 * e / N for e in exp_errors])
            summary(total, "local_recall_3_pct", recalls)
            condition = "排除數字 3" if key == "EXP05" else "只看 7 和 8"
            detail = f"，數字 3 的召回率 {mean(recalls):.2f}%" if key == "EXP05" else ""
            print(f"  {key} {condition}，{label}平均錯誤率 {100 * mean(exp_errors) / N:.2f}%{detail}。")


def performance():
    rows = table("performance", "model")
    check(len(rows) == 3, "推論效能應有三個模型")
    for key, (label, _) in CORE.items():
        row = rows[key,]
        width = 1200 if key == "EXP01" else 800
        params = (784 + 1) * width + (width + 1) * (width + 10)
        verify(row, parameters=params, weight_bytes=4 * params, weight_mib=4 * params / 2**20,
               batch_size=256, precision="FP32",
               peak_increment_mib=float(row["peak_allocated_mib"]) - float(row["baseline_mib"]))
        fields = ("mean_ms", "median_ms", "p95_ms", "sd_ms", "baseline_mib", "peak_increment_mib")
        values = [float(row[k]) for k in fields]
        median = float(row["median_ms"])
        check(all(math.isfinite(x) and x > 0 for x in values) and median <= float(row["p95_ms"]),
              f"{label} 的時間或顯存數值有誤")
        print(f"  {label}有 {params:,} 個參數，每批 256 筆的推論延遲中位數為 {median:.4f} 毫秒。")


def main():
    errors, correct3 = rebuild()
    core_and_pairs(errors)
    grid_and_subsets(errors, correct3)
    performance()
    print("八份 CSV 的一致性檢查通過。此程序只核對彙整數據，不執行訓練或推論。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, csv.Error, ZeroDivisionError) as exc:
        raise SystemExit(f"結果核對失敗，請檢查資料檔、欄位或記錄 {exc}") from None
