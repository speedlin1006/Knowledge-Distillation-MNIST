"""Rebuild tables and self-contained HTML without training or selecting checkpoints."""
import base64
import csv
import statistics
from common import REPORTS, RUNS, rows_to_csv, dump, read, write, load_pt
from train import CORE, REF_ERRORS, GRID, grid_key, check_saved, compare_students
import numpy as np

LABELS = dict(zip(CORE + ["EXP05", "EXP06"], ["教師", "一般學生", "蒸餾學生", "移除 3", "只保留 7、8"]))
COLORS = ["#216289", "#b75821", "#00786b", "#6460a0", "#911e4a"]


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei"]
    fonts = [f for f in candidates if f in available] + ["DejaVu Sans"]
    plt.rcParams.update({"font.family": fonts,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.unicode_minus": False, "text.color": "#193047",
                         "axes.labelcolor": "#193047", "axes.edgecolor": "#9bafbf"})
    return plt


def curve(out, histories):
    plt = plotting()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), layout="constrained")
    for name, history in histories.items():
        x = [int(r["epoch"]) for r in history]
        for ax, key in zip(axes, ["train_loss", "train_accuracy_pct"]):
            ax.plot(x, [float(r[key]) for r in history], label=LABELS[name],
                    color=COLORS[list(LABELS).index(name)], linewidth=1.9)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(lambda x, _: f"{x:.0e}")
    for ax, title in zip(axes, ["訓練目標值（對數刻度）", "訓練正確率（%）"]):
        ax.set_title(title, loc="left", pad=10)
        ax.grid(axis="y", alpha=.2)
        ax.set_xlabel("訓練輪數")
        ax.legend(frameon=False)
    fig.savefig(out/"curves.png", dpi=160)
    plt.close(fig)


def matrix(out, key, cm, title):
    cm = np.asarray(cm)
    plt = plotting()
    fig, ax = plt.subplots(figsize=(5.4, 5.1), layout="constrained")
    ax.imshow(np.log1p(cm), cmap="Blues", vmin=0, vmax=np.log1p(cm.max()))
    ax.set(xticks=range(10), yticks=range(10), xlabel="預測數字", ylabel="真實數字")
    ax.set_title(title, pad=10)
    for (r, c), n in np.ndenumerate(cm):
        ax.text(c, r, str(n), ha="center", va="center", fontsize=9,
                color="white" if n > 80 else ("#123047" if n else "#a0b2bd"))
    fig.savefig(out/f"{key}_confusion.png", dpi=160)
    plt.close(fig)
    rows_to_csv(out/f"{key}_confusion.csv",
                [{"true_digit": i, **{f"pred_{j}": n for j, n in enumerate(row)}} for i, row in enumerate(cm)])


def embed(path, alt):
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{alt}" src="data:image/png;base64,{data}">'


def table(headers, rows):
    heads = "".join(f"<th>{x}</th>" for x in headers)
    body = "".join("<tr>"+"".join(f"<td>{cell}</td>" for cell in row)+"</tr>" for row in rows)
    return f'<div class="wrap"><table><thead><tr>{heads}</tr></thead><tbody>{body}</tbody></table></div>'


def paired(parent):
    a, b = [load_pt(parent/k/"predictions.pt") for k in CORE[1:]]
    if not a["labels"].equal(b["labels"]):
        raise RuntimeError("Paired evaluation labels differ")
    ea, eb = [r["logits"].argmax(1) != r["labels"] for r in (a, b)]
    return dict(fixed=int((ea & ~eb).sum()), newly_wrong=int((~ea & eb).sum()),
                both_wrong=int((ea & eb).sum()), both_correct=int((~ea & ~eb).sum()))


STYLE = """
* {box-sizing:border-box}
body {margin:0;background:#f2f6f8;color:#16324a;font:16px/1.75 "Microsoft JhengHei",sans-serif}
main {max-width:1170px;margin:2rem auto;background:white;padding:3% 4%;border-top:6px solid #00786b}
header {color:#00675b;font-weight:bold;letter-spacing:.1em}
h1 {margin:.35rem 0;font-size:2rem}
h2 {font-size:1.25rem;margin:2rem 0 .8rem;border-bottom:1px solid #dbe6ee;padding-bottom:.3em}
strong {color:#00675b} .wrap {overflow:auto}
table {width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th {text-align:right;padding:.55rem .62rem;border-bottom:1px solid #dae4ea;white-space:nowrap}
td:first-child,th:first-child{text-align:left}
th {background:#183a53;color:white;font-size:.88rem}
img {width:100%;height:auto} figure {margin:0} aside {padding:.85rem 1rem;background:#eaf6f2}
.grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:12px}
p,footer {color:#445d70} a {color:#00675b}
@media print {main {margin:0;padding:0} figure,table,aside {break-inside:avoid} h2 {break-after:avoid}}
"""


def report(seed, root=RUNS, reports=REPORTS):
    out, parent = reports/f"seed{seed}", root/f"seed{seed}"
    results = {k: check_saved(parent/k) for k in LABELS if (parent/k/"result.json").exists()}
    if not results:
        raise FileNotFoundError(f"No completed experiments for seed {seed}")
    out.mkdir(parents=True, exist_ok=True)
    env = read(parent/"environment.json")
    histories, figures, flat, matched = {}, [], [], {}
    for k, result in results.items():
        cfg = result["config"]
        if cfg["scope"] != "full:train/test" or cfg["seed"] != seed:
            raise ValueError("Unexpected report scope")
        if cfg["alpha"] and results["EXP01"]["model_sha256"] != cfg["teacher_sha256"]:
            raise ValueError("Wrong teacher")
        with (parent/k/"epochs.csv").open(encoding="utf-8-sig") as f:
            histories[k] = list(csv.DictReader(f))
        for mode in ("raw", "adjusted"):
            metrics = result[mode]
            if not metrics:
                continue
            adjusted = mode == "adjusted"
            name = k + ("_adjusted" if adjusted else "")
            title = k + " " + LABELS[k] + ("（固定校正）" if adjusted else "")
            matrix(out, name, metrics["confusion"], title)
            figures.append("<figure>"+embed(out/f"{name}_confusion.png", title)+"</figure>")
            ref = REF_ERRORS.get(k)
            if k == "EXP05":
                ref = 109 if adjusted else 206
            paper_rate = (13.2 if adjusted else 47.3) if k == "EXP06" else ref / 100
            flat.append(dict(experiment=k, mode=mode, seed=seed, train_n=cfg["train_count"],
                             test_n=metrics["n"], paper_errors=ref, paper_error_pct=paper_rate,
                             measured_errors=metrics["errors"], measured_error_pct=100*metrics["errors"]/metrics["n"],
                             accuracy_pct=metrics["accuracy_pct"],
                             paper_recall_3_pct=((996 if adjusted else 877)*100/1010 if k=="EXP05" else None),
                             recall_3_pct=metrics["recall_3_pct"], parameters=result["parameters"],
                             epochs=cfg["epochs"], train_seconds=result["training_seconds"],
                             active_seconds=result["active_seconds"]))
    curve(out, histories)
    intro, note = "", ""
    if "EXP02" in results and "EXP03" in results:
        a, b = [results[k] for k in CORE[1:]]
        compare_students(a, b)
        matched = paired(parent)
        change = b["raw"]["errors"] - a["raw"]["errors"]
        delta = -100*change/a["raw"]["n"]
        matched.update(accuracy_change_pp=delta, error_change=change)
        intro = (f"<aside><strong>蒸餾學生相較一般學生，正確率 {delta:+.2f} 個百分點，"
                 f"錯誤數 {change:+d} 張。</strong> 逐張配對後，原本答錯而改善 {matched['fixed']} 張，"
                 f"新增錯誤 {matched['newly_wrong']} 張，兩者都答錯 {matched['both_wrong']} 張。</aside>")
        note = ("教師透過平移與正則化學到的類別相似度，可能透過軟目標傳給學生。"
                "軟標籤也可能傳遞誤判，溫度與損失比例會影響梯度。單一種子無法確認各因素的獨立效果。")
    rows_to_csv(out/"summary.csv", flat)
    dump(out/"summary.json", dict(summary=flat, paired=matched, environment=env, results=results))
    t = table(["實驗", "論文錯誤張數", "本機錯誤張數", "論文錯誤率", "本機錯誤率", "本機正確率", "本機 3 召回率", "輪數", "訓練秒數", "含存檔秒數"],
              [[r["experiment"]+" "+LABELS[r["experiment"]]+("（校正）" if r["mode"]=="adjusted" else ""),
                r["paper_errors"] if r["paper_errors"] is not None else "未提供",
                r["measured_errors"], f"{r['paper_error_pct']}%", f"{r['measured_error_pct']:.2f}%",
                f"{r['accuracy_pct']:.2f}%", f"{r['recall_3_pct']:.2f}%", r["epochs"], f"{r['train_seconds']:.2f}",
                f"{r['active_seconds']:.2f}"] for r in flat])
    special = ""
    if "EXP05" in results:
        special += "<p>EXP05 數字 3 召回率（分母 1,010 張）" + "，".join(
            f"{mode} {results['EXP05'][k]['recall_3_pct']:.2f}%" for mode, k in
            [("未校正", "raw"), ("固定加 3.5 後", "adjusted")]) + "。論文 98.6% 為校正後的該類召回率。</p>"
    if "EXP06" in results:
        special += "<p>EXP06 僅使用 7、8 訓練學生。校正採論文固定值，兩類 logits 各減 7.6。</p>"
    if special:
        special += "<p>校正與未校正共用同一模型，耗時只計一次。兩組均保留完整十類測試。</p>"
    doc = f"""<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MNIST 知識蒸餾實測｜種子 {seed}</title><style>{STYLE}</style>
<main><header>MNIST　／　知識蒸餾　／　種子 {seed}</header>
<h1>教師的軟標籤能否改善學生辨識？</h1>
<p>{env['gpu']}　·　PyTorch {env['torch']}　·　FP32　·　標準測試集 10,000 張</p>
{intro}<h2>論文與最後一輪實測</h2>{t}
<p>時間以秒計。訓練欄含逐批更新與統計，總耗時另含初始化、儲存及最終評估。各模型只用最後一輪評估，未以測試集選模。</p>
{special}<p>{note}</p>
<h2>學習曲線</h2>{embed(out/"curves.png","訓練曲線")}
<p>教師訓練含平移及 Dropout。一般學生採交叉熵，蒸餾學生另含溫度平方加權的 KL 散度。目標值尺度不同，請觀察各自收斂趨勢。</p>
<h2>測試混淆矩陣</h2><p>列為真值，欄為預測。數字表示張數，色深採對數縮放，對角線為分類正確。</p>
<div class="grid">{''.join(figures)}</div>
<footer>資料來源為本機正式實驗與 Hinton、Vinyals、Dean（2015）
<a href="https://arxiv.org/pdf/1503.02531#page=3">原論文第 2、3 節</a>。完整設定與數值另存於 summary.json。</footer></main></html>"""
    write(out/"summary.html", doc)
    print(out/"summary.html")


def grid_report(root=RUNS, reports=REPORTS):
    from phase2_audit import SEEDS, WIDTHS, TEMPS
    _grid_report(root, reports/"grid", WIDTHS, SEEDS, TEMPS)
    if any((root/f"seed{s}"/grid_key(w, 2.5)/"result.json").exists() for s in SEEDS for w in WIDTHS):
        _grid_report(root, reports/"grid_optional_T2.5", WIDTHS, SEEDS, [2.5])


def _grid_report(root, out, widths, seeds, temps):
    from phase2_audit import validate_grid, same_cfg
    rows, runs = [], []
    for w in widths:
        for t in temps:
            values = []
            for seed in seeds:
                parent = root/f"seed{seed}"
                directory = parent/grid_key(w, t)
                if not (directory/"result.json").exists():
                    continue
                item = read(directory/"result.json")
                teacher=read(parent/"EXP01"/"result.json")
                validate_grid(item, teacher, seed, w, t, str(directory))
                same_cfg(read(directory/"config.json"),item["config"],str(directory))
                values.append(item["raw"]["errors"])
                runs.append(dict(width=w, temperature=t, seed=seed, errors=values[-1],
                                 accuracy_pct=item["raw"]["accuracy_pct"], seconds=item["active_seconds"]))
            n = len(values)
            mean = statistics.mean(values) if n else None
            sd = statistics.stdev(values) if n >= 2 else None
            rows.append(dict(width=w, temperature=t, n=n, complete=n==len(seeds),
                             mean_errors=mean, sample_sd_errors=sd,
                             mean_accuracy_pct=100-mean/100 if n else None,
                             sample_sd_pp=sd/100 if sd is not None else None))
    rows_to_csv(out/"grid.csv", rows)
    if runs:
        rows_to_csv(out/"by_seed.csv", runs)
    dump(out/"grid.json", dict(aggregate=rows, runs=runs, seeds=seeds))
    plt = plotting()
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    a = np.array([r["mean_errors"] if r["complete"] else np.nan for r in rows]).reshape(len(widths), -1)
    im = ax.imshow(a, cmap="YlGnBu", aspect="auto")
    if np.isfinite(a).any():
        fig.colorbar(im, ax=ax, label="平均錯誤張數")
    for (i, j), x in np.ndenumerate(a):
        r = rows[i*len(temps)+j]
        text = f"{x:.1f}\n± {r['sample_sd_errors']:.1f}" if r["complete"] else f"{r['n']}/{len(seeds)}"
        ax.text(j, i, text, ha="center", va="center",
                color="white" if r["complete"] and im.norm(x) > .6 else "#183a53")
    ax.set(xticks=range(len(temps)), xticklabels=temps, yticks=range(len(widths)), yticklabels=widths,
           xlabel="蒸餾溫度", ylabel="每層隱藏單元數", title="測試錯誤張數（平均 ± 樣本標準差）｜空白底顯示完成種子數")
    fig.savefig(out/"heatmap.png", dpi=160)
    plt.close(fig)
    print(f"Grid: {len(runs)}/{len(rows)*len(seeds)}  {out}")
