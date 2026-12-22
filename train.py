"""Single-seed CUDA training. The last epoch is the only evaluation point."""
import random
import time
from common import (ROOT, RUNS, LOGS, SMOKE, torch, sha, now, dump, read, save_pt,
                    load_pt, rows_to_csv, require_cuda, probe)
from models import (build, translations, translate, constrain, objective,
                    logits, evaluate, calibrate, fingerprint)
from mnist import MNIST, subset

SETTINGS = read(ROOT / "settings.json")
CORE = ["EXP01", "EXP02", "EXP03"]
REF_ERRORS = dict(zip(CORE, [67, 146, 74]))
GRID = SETTINGS["grid"]


def log(root, text):
    line = f"{now()} {text}"
    print(line, flush=True)
    folder = LOGS if root == RUNS else root
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "progress.log").open("a", encoding="utf8") as fp:
        print(line, file=fp)


def grid_key(width, temperature):
    if width == SETTINGS["student"]["width"] and temperature == SETTINGS["student"]["temperature"]:
        return "EXP03"
    return f"GRID_w{width}_T{temperature:g}"


def config(exp, seed, data, ids, teacher_hash=None, width=None, temperature=None):
    t, s = SETTINGS["teacher"], SETTINGS["student"]
    teacher = exp == "EXP01"
    distill = exp not in CORE[:2]
    return dict(
        schema=1, experiment=exp, seed=seed,
        train_count=len(ids), evaluation_count=len(data.ty),
        scope="smoke:train[:1024]/train[1024:1280]" if data.smoke else "full:train/test",
        subset={"EXP05": "exclude 3", "EXP06": "only 7,8"}.get(exp, "all"),
        train_ids_sha256=sha(ids.numpy().tobytes()), mnist=data.hashes,
        teacher_sha256=teacher_hash, preprocess="uint8 / 255, original IDX order, FP32",
        width=t["width"] if teacher else (width or s["width"]),
        epochs=2 if data.smoke else (t if teacher else s)["epochs"],
        input_dropout=t["input_dropout"] if teacher else 0.,
        hidden_dropout=t["hidden_dropout"] if teacher else 0.,
        max_norm=t["max_norm"] if teacher else None, shift_pixels=t["shift_pixels"] if teacher else 0,
        temperature=(temperature or s["temperature"]) if distill else 1.,
        alpha=s["alpha"] if distill else 0., eval_temperature=1.,
        batch_size=SETTINGS["batch_size"], optimizer=SETTINGS["optimizer"],
        schedule=SETTINGS["schedule"], torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
        deterministic=True, order_seed=seed+10000, model="Linear-ReLU-Linear-ReLU-Linear",
        bias_adjustment={"EXP05": {"3": 3.5}, "EXP06": {"7": -7.6, "8": -7.6}}.get(exp))


def validate(cfg, saved):
    if cfg != saved:
        changed = [k for k in set(cfg) | set(saved) if cfg.get(k) != saved.get(k)]
        raise ValueError(f"設定或資料不符，保留既有結果並停止。差異欄位 {changed}")


def rng_state(order):
    return dict(python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(), order=order.get_state())


def restore_rng(state, order):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    order.set_state(state["order"])


def check_saved(folder):
    result = read(folder / "result.json")
    if sha((folder / "weights.pt").read_bytes()) != result["file_sha256"]:
        raise RuntimeError(f"Weight file differs: {folder}")
    return result


@torch.no_grad()
def teacher_targets(data, folder, expected):
    teacher = build(read(folder / "config.json"))
    teacher.load_state_dict(load_pt(folder / "weights.pt"))
    teacher.cuda().requires_grad_(False).eval()
    if fingerprint(teacher) != expected:
        raise RuntimeError("Teacher mismatch")
    # Original indices are retained even for the restricted transfer sets.
    cached = logits(teacher, data.x)
    sample = torch.tensor([19, 0, len(data.x)-1, 77], device="cuda")
    torch.testing.assert_close(cached[sample], teacher(data.x[sample]), atol=1e-4, rtol=2e-5)
    if cached.requires_grad or not torch.isfinite(cached).all():
        raise ValueError("Invalid teacher cache")
    return cached


def train_epoch(cfg, model, opt, data, ids, order, table, cache):
    model.train()
    shuffled = ids[torch.randperm(len(ids), generator=order)]
    digest = sha(shuffled.numpy().tobytes())
    totals = torch.zeros(4, dtype=torch.float64, device="cuda")
    for idx in shuffled.cuda().split(cfg["batch_size"]):
        x = data.x.index_select(0, idx)
        y = data.labels.index_select(0, idx)
        if table is not None:
            x = translate(x, table, torch.randint(len(table), (len(idx),), device="cuda"))
        target = cache.index_select(0, idx) if cache is not None else None
        opt.zero_grad(set_to_none=True)
        z = model(x)
        loss, ce, kd = objective(z, y, target, cfg["temperature"], cfg["alpha"])
        loss.backward()
        if data.smoke:
            if z.shape != (len(y), 10) or any(
                    p.grad is None or not torch.isfinite(p.grad).all() or p.grad.norm() == 0
                    for p in model.parameters()):
                raise RuntimeError("Smoke output/gradient check failed")
        opt.step()
        if cfg["max_norm"]:
            constrain(model, cfg["max_norm"])
        with torch.no_grad():
            totals[:3].add_(torch.stack((loss, ce, kd)), alpha=len(y))
            totals[3].add_((z.argmax(1) == y).sum())
    values = (totals / len(ids)).cpu()
    if not torch.isfinite(values).all():
        raise RuntimeError("Non-finite training metrics")
    return dict(train_loss=values[0].item(), ce=values[1].item(), t2_kl=values[2].item(),
                train_accuracy_pct=100*values[3].item(), order_sha256=digest)


class Experiment:
    def __init__(self, data, seed, root=RUNS):
        require_cuda()
        if (root == RUNS) == data.smoke:
            raise ValueError("Smoke and formal results must remain separate")
        self.root = root
        self.folder = root / f"seed{seed}"
        self.seed = seed
        self.data = data
        self.cache = self.cache_hash = None

    def run(self, exp, width=None, temperature=None, stop_after=None):
        teacher_hash = None
        teacher_dir = self.folder / "EXP01"
        if exp not in CORE[:2]:
            teacher_hash = self.run("EXP01")["model_sha256"]
        seed, data = self.seed, self.data
        ids = subset(data.y, exp)
        cfg = config(exp, seed, data, ids, teacher_hash, width, temperature)
        key = grid_key(cfg["width"], cfg["temperature"]) if exp == "EXP03" else exp
        folder = self.folder / key
        name = f"seed={seed} {key}"
        path = folder / "config.json"
        checkpoint = folder / "latest.pt"
        if path.exists():
            validate(cfg, read(path))
            if (folder / "result.json").exists():
                result = check_saved(folder)
                validate(cfg, result["config"])
                log(self.root, f"SKIP {name} completed")
                return result
        elif folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"Missing config, refusing to overwrite {folder}")
        else:
            dump(path, cfg)

        started_at, t0 = now(), time.perf_counter()
        log(self.root, f"START {name} n={len(ids)} epochs={cfg['epochs']} cuda:0")
        if teacher_hash and self.cache_hash != teacher_hash:
            self.cache = teacher_targets(data, teacher_dir, teacher_hash)
            self.cache_hash = teacher_hash
        random.seed(seed)
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(cfg["order_seed"])
        model = build(cfg).cuda()
        init_hash = fingerprint(model)
        params = cfg["optimizer"].copy()
        if params.pop("name") != "Adam" or cfg["schedule"]["name"] != "CosineAnnealingLR":
            raise ValueError("Unsupported optimizer or scheduler")
        opt = torch.optim.Adam(model.parameters(), **params)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg["epochs"], eta_min=cfg["schedule"]["eta_min"])
        table = translations(cfg["shift_pixels"], "cuda") if cfg["shift_pixels"] else None
        history, prior = [], 0.
        if checkpoint.exists():
            state = load_pt(checkpoint)
            validate(cfg, state["config"])
            history = state["history"]
            if (state["init_sha256"] != init_hash or len(history) != state["epoch"]
                    or state["scheduler"]["last_epoch"] != len(history)):
                raise RuntimeError("Invalid checkpoint state")
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            restore_rng(state["rng"], order)
            prior, started_at = state["active_seconds"], state["started_at"]
            log(self.root, f"RESUME {name} from epoch {len(history)}")
            del state
        if history:
            rows_to_csv(folder / "epochs.csv", history)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for epoch in range(len(history)+1, cfg["epochs"]+1):
            start = time.perf_counter()
            lr = opt.param_groups[0]["lr"]
            metrics = train_epoch(cfg, model, opt, data, ids, order, table,
                                  self.cache if teacher_hash else None)
            scheduler.step()
            torch.cuda.synchronize()
            row = dict(epoch=epoch, lr=lr, **metrics, train_seconds=time.perf_counter()-start)
            history.append(row)
            weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            save_pt(folder / "epochs" / f"epoch_{epoch:04}.pt", weights)
            save_pt(checkpoint, dict(epoch=epoch, config=cfg, init_sha256=init_hash,
                    model=weights, optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                    rng=rng_state(order), history=history, started_at=started_at,
                    active_seconds=prior+time.perf_counter()-t0))
            rows_to_csv(folder / "epochs.csv", history)
            elapsed = prior + time.perf_counter()-t0
            eta = elapsed/epoch*(cfg["epochs"]-epoch)
            log(self.root, f"{name} {epoch}/{cfg['epochs']} loss={row['train_loss']:.5f} "
                f"train_acc={row['train_accuracy_pct']:.3f}% lr={lr:.7f} elapsed={elapsed:.1f}s ETA={eta:.1f}s")
            if stop_after == epoch:
                return None

        z = logits(model, data.tx).cpu()
        test = evaluate(z, data.ty)
        adjusted = evaluate(calibrate(z, exp), data.ty) if cfg["bias_adjustment"] else None
        save_pt(folder / "predictions.pt", dict(logits=z, labels=data.ty))
        save_pt(folder / "weights.pt", {k: v.cpu() for k, v in model.state_dict().items()})
        result = dict(config=cfg, key=key, started_at=started_at, finished_at=now(),
                      model_sha256=fingerprint(model), init_sha256=init_hash,
                      file_sha256=sha((folder / "weights.pt").read_bytes()),
                      order_sha256=sha("".join(r["order_sha256"] for r in history).encode()),
                      parameters=sum(p.numel() for p in model.parameters()),
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      raw=test, adjusted=adjusted, training_seconds=sum(r["train_seconds"] for r in history),
                      active_seconds=prior+time.perf_counter()-t0)
        dump(folder / "result.json", result)
        log(self.root, f"DONE {name} errors={test['errors']}/{test['n']} "
            f"acc={test['accuracy_pct']:.2f}% elapsed={result['active_seconds']:.2f}s")
        return result


def compare_students(baseline, distilled):
    for field in ("init_sha256", "order_sha256", "parameters"):
        if baseline[field] != distilled[field]:
            raise RuntimeError(f"Student mismatch: {field}")
    a, b = baseline["config"], distilled["config"]
    for field in a.keys() - {"experiment", "temperature", "alpha", "teacher_sha256"}:
        if a[field] != b[field]:
            raise RuntimeError(f"Student settings differ: {field}")


def smoke():
    info = probe()
    data = MNIST(smoke=True).cuda()
    # Never overwrite a previous smoke run.
    root = SMOKE / time.strftime("%Y%m%d_%H%M%S")
    root.mkdir(parents=True, exist_ok=False)
    dump(root / "cuda.json", info)
    stage = Experiment(data, 42, root)
    teacher = stage.run("EXP01", stop_after=1)
    if teacher is not None:
        raise RuntimeError("missing interruption")
    resumed = Experiment(data, 42, root)
    a = resumed.run("EXP01")
    b = Experiment(data, 42, root / "continuous").run("EXP01")
    if a["model_sha256"] != b["model_sha256"] or a["order_sha256"] != b["order_sha256"]:
        raise RuntimeError("Resume mismatch")
    baseline, distilled = resumed.run("EXP02"), resumed.run("EXP03")
    compare_students(baseline, distilled)
    for exp in CORE:
        result = check_saved(resumed.folder / exp)
        if result["init_sha256"] == result["model_sha256"]:
            raise RuntimeError("Weight update missing")
        loaded = build(result["config"])
        loaded.load_state_dict(load_pt(resumed.folder / exp / "weights.pt"))
        if fingerprint(loaded) != result["model_sha256"]:
            raise RuntimeError("Weight verification failed")
    dump(root / "passed.json", dict(time=now(), resume_exact=True, paired_students=True,
                                    teacher_sha256=a["model_sha256"], scope="smoke only"))
    log(root, "PASS smoke: data, forward, gradients, caching, paired students, save/load, exact resume")
    return root


def core(seed=42):
    info = probe()
    data = MNIST().cuda()
    suite = Experiment(data, seed)
    if not (suite.folder / "environment.json").exists():
        dump(suite.folder / "environment.json", info)
        dump(suite.folder / "mnist.json", data.info)
    results = [suite.run(exp) for exp in CORE]
    compare_students(*results[1:])
    return results
