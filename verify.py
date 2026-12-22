"""Verify saved evidence without running any training step."""
import csv
import math
import sys
from common import RUNS, REPORTS, torch, sha, dump, read, load_pt, require_cuda, now, rows_to_csv
from models import build, logits, evaluate, fingerprint
from mnist import MNIST
from train import CORE, compare_students, check_saved, config, validate
from reporting import paired


def verify(seed=42):
    if not __debug__:
        raise RuntimeError("Do not run verification with -O")
    require_cuda()
    parent = RUNS / f"seed{seed}"
    out = REPORTS / f"seed{seed}"
    data = MNIST().cuda()
    summary = read(out/"summary.json")
    results = [check_saved(parent / name) for name in CORE]
    compare_students(*results[1:])
    checks = {}
    raw_errors = []
    predictions = []
    for exp, result in zip(CORE, results):
        folder = parent/exp
        cfg = result["config"]
        validate(cfg, config(exp, seed, data, torch.arange(60000),
                             results[0]["model_sha256"] if exp == "EXP03" else None))
        assert summary["results"][exp] == result
        assert read(folder/"config.json") == cfg
        state = load_pt(folder/"latest.pt")
        assert state["config"] == cfg
        n = cfg["epochs"]
        assert state["epoch"] == state["scheduler"]["last_epoch"] == n
        assert state["optimizer"]["state"] and set(state["rng"]) == {"python", "cpu", "cuda", "order"}
        steps = n*math.ceil(len(data.y)/cfg["batch_size"])
        assert all(int(v["step"]) == steps for v in state["optimizer"]["state"].values())
        with (folder/"epochs.csv").open(encoding="utf-8-sig") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == len(state["history"]) == n
        order = torch.Generator().manual_seed(cfg["order_seed"])
        for i, row in enumerate(rows, 1):
            assert int(row["epoch"]) == i
            assert row == {k: str(v) for k, v in state["history"][i-1].items()}
            assert (folder/"epochs"/f"epoch_{i:04}.pt").stat().st_size > 4*result["parameters"]
            assert sha(torch.randperm(60000, generator=order).numpy().tobytes()) == row["order_sha256"]
        assert order.get_state().equal(state["rng"]["order"])

        torch.manual_seed(seed)
        model = build(cfg)
        assert fingerprint(model) == result["init_sha256"]
        model.load_state_dict(load_pt(folder/"weights.pt"))
        assert fingerprint(model) == result["model_sha256"]
        saved = load_pt(folder/"epochs"/f"epoch_{n:04}.pt")
        for k, v in model.state_dict().items():
            assert v.equal(state["model"][k]) and v.equal(saved[k])
        max_norms = [float(p.detach().norm(dim=1).max()) for p in model.parameters() if p.ndim == 2]
        if cfg["max_norm"]:
            assert max(max_norms) <= cfg["max_norm"] + 1e-5
        z = logits(model.cuda(), data.tx).cpu()
        predictions.append(z.argmax(1))
        pred = load_pt(folder/"predictions.pt")
        assert pred["logits"].equal(z) and pred["labels"].equal(data.ty)
        assert evaluate(z, data.ty) == result["raw"]
        with (out/f"{exp}_confusion.csv").open(encoding="utf-8-sig") as fp:
            cm = [list(map(int, r[1:])) for r in list(csv.reader(fp))[1:]]
        assert cm == result["raw"]["confusion"]
        raw_errors.append([sum(row)-row[i] for i, row in enumerate(cm)])
        checks[exp] = dict(epochs=n, steps=steps, errors=result["raw"]["errors"],
                           max_norm_per_linear=max_norms, final_logits_bitwise_equal=True,
                           checked_all_order_hashes=True, checked_checkpoint_and_last_weights=True)
    changes = paired(parent)
    assert all(summary["paired"][k] == v for k, v in changes.items())
    per_digit = [dict(digit=i, n=int((data.ty==i).sum()), teacher=a, baseline=b,
                      distilled=c, delta_errors=c-b) for i, (a,b,c) in enumerate(zip(*raw_errors))]
    t, b, d = predictions
    y = data.ty
    agreement = dict(baseline_teacher=int((b==t).sum()), distilled_teacher=int((d==t).sum()),
                     fixed_and_teacher_correct=int(((b!=y)&(d==y)&(t==y)).sum()),
                     new_errors_matching_teacher=int(((b==y)&(d!=y)&(d==t)).sum()),
                     teacher_wrong_distilled_right=int(((t!=y)&(d==y)).sum()),
                     teacher_right_distilled_wrong=int(((t==y)&(d!=y)).sum()))
    rows_to_csv(out/"errors_by_digit.csv", per_digit)
    rows_to_csv(out/"prediction_comparison.csv",
                [dict(test_id=i, truth=label, teacher=pt, baseline=pb, distilled=pd)
                 for i, (label, pt, pb, pd) in enumerate(torch.stack([y,t,b,d], 1).tolist())])
    info = dict(time=now(), seed=seed, verified=checks, paired=changes, per_digit=per_digit,
                teacher_agreement=agreement)
    dump(out/"verification.json", info)
    print(info)


if __name__ == "__main__":
    verify(int(sys.argv[1]) if len(sys.argv)>1 else 42)
