"""Command line for the eight MNIST experiments."""
import argparse
import itertools
import sys
import traceback
from contextlib import contextmanager
from common import RUNS, TMP, dump, probe
from mnist import MNIST
from train import GRID, Experiment, core, smoke, log


@contextmanager
def exclusive():
    with (TMP / "training.lock").open("a+b") as f:
        if sys.platform != "win32":
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise RuntimeError("已有實驗正在執行，請查看 logs/progress.log") from e
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
            return
        import msvcrt
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise RuntimeError("已有實驗正在執行，請查看 logs/progress.log") from e
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def parse():
    p = argparse.ArgumentParser(description="MNIST 知識蒸餾。預設只執行三組核心實驗。")
    choices = ["core", "check", "smoke", "report", "grid-report"] + [f"EXP{i:02}" for i in range(1, 9)]
    p.add_argument("job", nargs="?", default="core", choices=choices)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, choices=GRID["widths"])
    p.add_argument("--temperature", type=float, choices=GRID["temperatures"] + [2.5])
    p.add_argument("--all-grid", action="store_true", help="明確啟用完整的 105 組網格")
    args = p.parse_args()
    grid = args.job in ("EXP04", "EXP07")
    if grid and args.all_grid and (args.width or args.temperature or args.seed != 42):
        p.error("--all-grid 固定使用 settings.json 列出的三種種子及全部寬度與溫度")
    if grid and not args.all_grid and not (args.width and args.temperature):
        p.error("請指定 --width 及 --temperature，或明確使用 --all-grid")
    if not grid and (args.all_grid or args.width or args.temperature):
        p.error("網格參數限 EXP04、EXP07")
    if grid and args.seed not in GRID["seeds"]:
        p.error("網格種子請使用 settings.json 指定的 42、43 或 44")
    if not 0 <= args.seed < 2**32:
        p.error("seed must be in 0..4294967295")
    return args


def run_job(args):
    from reporting import report, grid_report
    seed, job = args.seed, args.job
    if job == "report":
        return report(seed)
    if job == "grid-report":
        return grid_report()
    if job == "check":
        print(probe())
        print(MNIST().info)
        return
    if job == "smoke":
        return smoke()
    if job == "EXP08":
        from benchmark import benchmark
        return benchmark(seed)
    if job == "core":
        core(seed)
        return report(seed)

    info = probe()
    data = MNIST().cuda()
    seeds = GRID["seeds"] if args.all_grid else [seed]
    for s in seeds:
        suite = Experiment(data, s)
        if not (suite.folder / "environment.json").exists():
            dump(suite.folder / "environment.json", info)
            dump(suite.folder / "mnist.json", data.info)
        if job in ("EXP04", "EXP07"):
            points = (itertools.product(GRID["widths"], GRID["temperatures"]) if args.all_grid
                      else [(args.width, args.temperature)])
            for width, temperature in points:
                suite.run("EXP03", width, temperature)
            grid_report()
        else:
            suite.run(job)
            report(s)


if __name__ == "__main__":
    args = parse()
    try:
        with exclusive():
            run_job(args)
    except KeyboardInterrupt:
        log(RUNS, "STOP 已中斷，重新執行同一指令即可從上次完成的 epoch 繼續。")
        sys.exit(130)
    except Exception:
        log(RUNS, "FAILED\n" + traceback.format_exc())
        sys.exit(1)
