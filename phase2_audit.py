"""Validate new MNIST runs against the published experimental design."""
import argparse
import csv
import hashlib
import itertools
import math
import statistics
from functools import lru_cache
from pathlib import Path

from common import RUNS, REPORTS, torch, sha, read, dump, rows_to_csv, load_pt, require_cuda, now
from mnist import MNIST
from models import build, fingerprint, logits
from train import CORE, grid_key

SEEDS = (42,43,44)
WIDTHS = (30,100,300,500,800)
TEMPS = (1,2,4,8,10,20,40)
SPECIAL = ("EXP05","EXP06")
OUT = REPORTS/"phase2"
REFERENCE = Path(__file__).with_name("reference_configs.json")


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected(seed, exp, width=None, temp=None, teacher=None, ids=None, *, runtime=None):
    """Keep the published hyperparameters independent of settings.json and run outputs."""
    ref = read(REFERENCE)
    base = "EXP03" if exp in SPECIAL else exp
    cfg = ref["shared"]
    cfg.update(ref["experiments"][base])
    # Full audit replays on the training device. Grid reports can run on a different host.
    if runtime is None:
        runtime = {"torch": str(torch.__version__),
                   "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    cfg.update(seed=seed, order_seed=seed+10000, experiment=exp, teacher_sha256=teacher,
               torch=runtime["torch"], gpu=runtime["gpu"])
    if width is not None:
        cfg.update(width=width, temperature=temp)
    if exp in SPECIAL:
        no3 = exp=="EXP05"
        cfg.update(train_count=53869 if no3 else 12116, subset="exclude 3" if no3 else "only 7,8",
                   train_ids_sha256=sha(ids.numpy().tobytes()),
                   bias_adjustment={"3":3.5} if no3 else {"7":-7.6,"8":-7.6})
    return cfg


def same_cfg(cfg, ref, name):
    diff = sorted(k for k in cfg.keys() | ref.keys() if k not in cfg or k not in ref or cfg[k]!=ref[k])
    check(not diff, f"{name} 設定與參考條件不符 {diff}")


def validate_grid(item, teacher, seed, width, temp, name):
    runtime = teacher["config"]
    for field in ("gpu", "torch"):
        check(isinstance(runtime.get(field), str) and runtime[field].strip(),
              f"{name} teacher missing {field}")
    same_cfg(runtime, expected(seed, "EXP01", runtime=runtime), f"{name} teacher")
    same_cfg(item["config"], expected(seed, "EXP03", width, temp, teacher["model_sha256"],
                                      runtime=runtime), name)
    check(item["key"]==grid_key(width,temp),f"{name} key mismatch")
    m=item["raw"]
    check(m["n"]==10000 and 0<=m["errors"]<=10000
          and m["accuracy_pct"]==(10000-m["errors"])/100, f"{name} invalid denominator or accuracy")


def design():
    for s in SEEDS:
        for e in CORE+list(SPECIAL):
            yield s,e,None,None
        for w,t in itertools.product(WIDTHS,TEMPS):
            if (w,t)!=(800,20):
                yield s,"EXP03",w,t


def key(exp,w,t):
    return grid_key(w,t) if w else exp


def counts(z, labels, context):
    check(z.shape==(10000,10) and z.dtype==torch.float32 and torch.isfinite(z).all().item(),
          f"{context} logits must be finite FP32 [10000,10]")
    pred = z.argmax(1)
    cm = torch.zeros((10,10),dtype=torch.long)
    for digit in range(10):
        cm[digit]=torch.bincount(pred[labels==digit],minlength=10)
    correct = int((pred==labels).sum())
    check(int(cm[3].sum())==1010, f"{context} digit 3 denominator")
    return dict(n=10000,correct=correct,errors=10000-correct,accuracy_pct=correct/100,
                recall_3_pct=int(cm[3,3])*100/1010,confusion=cm.tolist())


def recompute(pred, y, exp):
    z=pred["logits"]
    check(torch.equal(pred["labels"],y) and pred["labels"].dtype==y.dtype,
          f"{exp} test labels or original order changed")
    raw=counts(z,y,exp)
    adj=None
    if exp in SPECIAL:
        copy=z.clone()
        if exp=="EXP05":
            copy[:,3]+=3.5
        else:
            copy[:,[7,8]]-=7.6
        adj=counts(copy,y,exp+" adjusted")
    return raw,adj


def readrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def orders(seed, exp_group, n_epochs):
    ids=indices[exp_group]
    generator=torch.Generator().manual_seed(seed+10000)
    seq=[sha(ids[torch.randperm(len(ids),generator=generator)].numpy().tobytes())
         for _ in range(n_epochs)]
    return seq, generator.get_state()


def one(folder, data, seed, exp, w, temp, teacher):
    name=folder.name
    r=read(folder/"result.json")
    scope=exp if exp in SPECIAL else "full"
    ids=indices[scope]
    cfg=expected(seed,exp,w,temp,teacher,ids)
    check(r["key"]==name,f"{name} wrong key")
    same_cfg(r["config"],cfg,name+" result")
    same_cfg(read(folder/"config.json"),cfg,name)
    check(len(ids)==cfg["train_count"] and sha(ids.numpy().tobytes())==cfg["train_ids_sha256"],
          "subset count / original sample IDs")
    check(cfg["mnist"]==data.hashes and len(data.ty)==cfg["evaluation_count"]==10000,
          "MNIST hashes or test size")
    n=cfg["epochs"]
    steps=n*math.ceil(len(ids)/cfg["batch_size"])
    state=load_pt(folder/"latest.pt")
    same_cfg(state["config"],cfg,name+" checkpoint")
    check(n==state["epoch"]==state["scheduler"]["last_epoch"]==state["scheduler"]["T_max"],
          "checkpoint/scheduler epoch")
    check(state["scheduler"]["eta_min"]==.00002 and state["optimizer"]["state"] and
          all(int(x["step"])==steps for x in state["optimizer"]["state"].values()),"Adam steps or scheduler")
    rows=readrows(folder/"epochs.csv")
    check(len(rows)==len(state["history"])==n,"epoch log length")
    seq, final_rng=orders(seed,scope,n)
    for i,row in enumerate(rows,1):
        check(row=={k:str(v) for k,v in state["history"][i-1].items()},f"epoch {i} log differs")
        check(int(row["epoch"])==i and row["order_sha256"]==seq[i-1],f"epoch {i} sampler mismatch")
        lr=2e-5+(.001-2e-5)*(1+math.cos(math.pi*(i-1)/n))/2
        check(math.isclose(float(row["lr"]),lr,rel_tol=1e-9),f"epoch {i} lr mismatch")
        check(all(math.isfinite(float(row[k])) for k in ("train_loss","ce","t2_kl","train_accuracy_pct","train_seconds")),
              f"epoch {i} non-finite metrics")
        check((folder/"epochs"/f"epoch_{i:04}.pt").stat().st_size>4*r["parameters"],f"epoch {i} weight size")
    check(sha("".join(seq).encode())==r["order_sha256"] and torch.equal(final_rng,state["rng"]["order"]),
          "sampler summary or state")
    check(digest(folder/"weights.pt")==r["file_sha256"],"weight file SHA-256")
    torch.manual_seed(seed)
    model=build(cfg)
    check(fingerprint(model)==r["init_sha256"]==state["init_sha256"], "wrong fresh initialization")
    check(sum(p.numel() for p in model.parameters())==r["parameters"],"wrong parameter count")
    model.load_state_dict(load_pt(folder/"weights.pt"))
    last=load_pt(folder/"epochs"/f"epoch_{n:04}.pt")
    check(all(v.equal(last[k]) and v.equal(state["model"][k]) for k,v in model.state_dict().items()),
          "last epoch, final weights and checkpoint disagree")
    check(fingerprint(model)==r["model_sha256"],"parameter SHA-256 mismatch")
    pred=load_pt(folder/"predictions.pt")
    raw,adj=recompute(pred,data.ty,exp)
    check(r["raw"]==raw and r["adjusted"]==adj,"stored raw/adjusted metrics or confusion differ")
    check(logits(model.cuda(),data.tx).cpu().equal(pred["logits"]),"CUDA replay does not match saved logits")
    check(r["active_seconds"]>=r["training_seconds"]>0 and math.isclose(
          sum(float(row["train_seconds"]) for row in rows),r["training_seconds"]), "timing mismatch")
    return dict(seed=seed,key=name,status="PASS",width=cfg["width"],temperature=cfg["temperature"],
                alpha=cfg["alpha"],train_n=len(ids),test_n=len(data.ty),epochs=n,steps=steps,
                errors=raw["errors"],accuracy_pct=raw["accuracy_pct"],
                adjusted_errors=adj["errors"] if adj else None,
                adjusted_accuracy_pct=adj["accuracy_pct"] if adj else None,
                train_ids_sha256=cfg["train_ids_sha256"],teacher_sha256=teacher,
                init_sha256=r["init_sha256"],order_sha256=r["order_sha256"],
                model_sha256=r["model_sha256"],file_sha256=r["file_sha256"],
                predictions_sha256=digest(folder/"predictions.pt"), config_sha256=digest(folder/"config.json"),
                result_sha256=digest(folder/"result.json"),epochs_sha256=digest(folder/"epochs.csv"),
                cuda_replay_equal=True,labels_and_logits_ok=True,metrics_and_matrix_ok=True,
                checkpoint_ok=True,order_and_lr_all_epochs=True,active_seconds=r["active_seconds"])


def performance():
    import numpy as np
    folder=RUNS/"seed42"/"EXP08"
    perf=read(folder/"result.json")
    config=perf["config"]
    check((config["batch_size"],config["warmup"],config["repeats"],config["dtype"])==(256,100,500,"FP32"),
          "EXP08 benchmark settings changed")
    check(config["weights"]==[read(folder.parent/k/"result.json")["model_sha256"] for k in CORE],
          "EXP08 wrong models")
    check(config["gpu"]==torch.cuda.get_device_name() and config["torch"]==str(torch.__version__),
          "EXP08 device or PyTorch mismatch")
    check([x["model"] for x in perf["rows"]]==CORE,"EXP08 missing model")
    check(readrows(folder/"performance.csv")==[{k:str(v) for k,v in x.items()} for x in perf["rows"]],
          "EXP08 CSV mismatch")
    for r in perf["rows"]:
        k=r["model"]
        samples=perf["samples_ms"][k]
        check(len(samples)==500 and all(math.isfinite(x) and x>0 for x in samples),f"EXP08 {k} invalid samples")
        for field,val in [("median_ms",statistics.median(samples)),("p95_ms",np.percentile(samples,95)),
                          ("mean_ms",statistics.mean(samples)),("sd_ms",statistics.stdev(samples))]:
            check(math.isclose(r[field],val),f"EXP08 {k} {field} mismatch")
        check(r["weight_bytes"]==r["parameters"]*4 and r["parameters"]==(2395210 if k=="EXP01" else 1276810),
              "EXP08 parameter mismatch")
        check(r["peak_increment_mib"]==r["peak_allocated_mib"]-r["baseline_mib"]>0,"EXP08 memory mismatch")
    return perf


indices={}
def audit(stage="final"):
    require_cuda()
    reference_sha256 = digest(REFERENCE)
    data=MNIST().cuda()
    indices.update(full=torch.arange(60000),EXP05=torch.where(data.y!=3)[0],
                   EXP06=torch.where((data.y==7)|(data.y==8))[0])
    orders.cache_clear()
    accepted=[]
    teacher={}
    paired={}
    failures=[]
    for s,e,w,t in design():
        f=RUNS/f"seed{s}"/key(e,w,t)
        if stage=="existing" and not (f/"result.json").exists():
            continue
        try:
            th=None if e in CORE[:2] else teacher[s]
            row=one(f,data,s,e,w,t,th)
            if e=="EXP01":
                teacher[s]=row["model_sha256"]
            elif e not in SPECIAL:
                fields=["init_sha256","order_sha256","epochs","steps","train_ids_sha256"]
                signature=tuple(row[k] for k in fields)
                check(paired.setdefault((s,row["width"]),signature)==signature,"paired student mismatch")
            accepted.append(row)
        except Exception as ex:
            failures.append(dict(seed=s,key=f.name,status="FAIL",reason=str(ex),kind=type(ex).__name__))
            print("FAILED",f.name,ex,flush=True)
    bench=None
    if stage=="final" or (RUNS/"seed42"/"EXP08"/"result.json").exists():
        bench=performance()
    store=OUT/("validation" if stage=="final" else "existing")
    check(digest(REFERENCE) == reference_sha256, "Reference configuration changed during audit")
    dump(store.with_suffix(".json"),dict(time=now(),scope=stage,accepted=accepted,failures=failures,
          reference_sha256=reference_sha256,
          benchmark_verified=bool(bench),student_pairs=len(paired),test_labels_sha256=sha(data.ty.numpy().tobytes())))
    if accepted:
        rows_to_csv(store.with_suffix(".csv"),accepted)
    check(not failures,f"{len(failures)} 個驗收錯誤，請查看 {store}.json")
    if stage=="final":
        check(len(accepted)==117 and len(paired)==15 and len(teacher)==3, "incomplete set of 117 results")
    print(f"PASS {len(accepted)} results, {len(paired)} seed-width groups, EXP08={bool(bench)}")
    return accepted


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--existing",action="store_true")
    args=p.parse_args()
    from run import exclusive
    with exclusive():
        audit("existing" if args.existing else "final")
