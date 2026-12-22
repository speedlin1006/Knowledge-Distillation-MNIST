"""Fast unit tests plus isolated CUDA integration checks on training-only smoke data."""
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from common import torch, TMP, SMOKE, RUNS, now, read, dump, load_pt, require_cuda
from models import mlp, objective, translations, translate, constrain, calibrate, evaluate
from train import GRID, Experiment, grid_key, validate, compare_students
from mnist import MNIST, subset
from benchmark import benchmark
from reporting import grid_report


class UnitTests(unittest.TestCase):
    def test_objective_and_gradient(self):
        z = torch.tensor([[2., -3., 4.], [3., 2., 7.]], dtype=torch.double, requires_grad=True)
        t = torch.tensor([[9., 2., 5.], [0., 2., 1.]], dtype=torch.double, requires_grad=True)
        y = torch.tensor([1, 0])
        ce = -z.log_softmax(1)[torch.arange(2), y].mean()
        self.assertTrue(torch.allclose(ce, objective(z, y)[0]))
        for temp in [1., 2.5, 20., 40.]:
            p, q = (t/temp).softmax(1), (z/temp).softmax(1)
            expected = .1*ce + .9*temp**2*(p*(p.log()-q.log())).sum()/2
            loss, _, kd = objective(z, y, t, temp, .9)
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertIsNone(t.grad)
            self.assertTrue(z.grad.isfinite().all())
            self.assertGreater(kd, 0)
            z.grad = None

    def test_all_translations_zero_padded(self):
        x = torch.zeros(25, 28, 28)
        x[:, 14, 14] = 1
        x[:, 0, 0] = 2
        y = translate(x.flatten(1), translations(2, "cpu"), torch.arange(25)).view(-1, 28, 28)
        for i, (dy, dx) in enumerate(itertools.product(range(-2,3), repeat=2)):
            self.assertEqual(y[i, 14+dy, 14+dx], 1)
            self.assertEqual(y[i].sum(), 3 if dy>=0 and dx>=0 else 1)
        self.assertTrue(y[12].equal(x[12]))

    def test_norm_per_neuron(self):
        model = mlp(30)
        with torch.no_grad():
            for layer in model:
                if isinstance(layer, torch.nn.Linear):
                    layer.weight[0].fill_(10.)
                    layer.weight[1].zero_()
        constrain(model, 3.)
        for layer in model:
            if isinstance(layer, torch.nn.Linear):
                self.assertLessEqual(layer.weight.norm(dim=1).max().item(), 3.00001)
                self.assertEqual(layer.weight[1].norm(), 0.)

    def test_bias_is_fixed_and_not_inplace(self):
        z = torch.zeros(10,10)
        a, b = calibrate(z, "EXP05"), calibrate(z, "EXP06")
        self.assertTrue((a[:, 3] == 3.5).all() and a.count_nonzero() == 10)
        self.assertTrue((b[:, 7:9] == -7.6).all() and b.count_nonzero() == 20)
        self.assertEqual(z.count_nonzero(), 0)
        self.assertEqual(evaluate(a, torch.arange(10))["recall_3_pct"], 100)

    def test_filters(self):
        d = MNIST()
        a, b = subset(d.y, "EXP05"), subset(d.y, "EXP06")
        self.assertEqual([len(a), len(b), len(d.ty)], [53869,12116,10000])
        self.assertFalse((d.y[a]==3).any())
        self.assertEqual(d.y[b].unique().tolist(), [7,8])

    def test_grid_alias(self):
        keys = {grid_key(w,t) for w,t in itertools.product(GRID["widths"], GRID["temperatures"])}
        self.assertEqual(len(keys)*len(GRID["seeds"]), 105)
        self.assertEqual(grid_key(800,20.), "EXP03")

    def test_config_refusal(self):
        for key in ["scope", "train_ids_sha256", "epochs", "teacher_sha256", "temperature"]:
            with self.assertRaises(ValueError):
                validate({key: "a"}, {key: "b"})

    def test_no_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                require_cuda()


    def test_grid_statistics_in_temporary_fixture(self):
        # Synthetic counts live only in a temporary unit-test directory.
        with tempfile.TemporaryDirectory(dir=TMP) as tmp:
            root = Path(tmp)
            for s, n in zip(GRID["seeds"], [1, 2, 3]):
                p = root/f"seed{s}"
                from phase2_audit import expected
                cfg = expected(s,"EXP03",800,20,str(s))
                dump(p/"EXP01"/"result.json", dict(config=expected(s,"EXP01"),model_sha256=str(s)))
                dump(p/"EXP03"/"config.json",cfg)
                dump(p/"EXP03"/"result.json", dict(key="EXP03",config=cfg, raw=dict(n=10000,errors=n, accuracy_pct=(10000-n)/100),
                                                    active_seconds=0.))
            grid_report(root, root)
            rows = read(root/"grid"/"grid.json")["aggregate"]
            self.assertEqual(len(rows), 35)
            complete = [r for r in rows if r["complete"]]
            self.assertEqual(len(complete), 1)
            self.assertEqual(complete[0]["mean_errors"], 2)
            self.assertEqual(complete[0]["sample_sd_errors"], 1)


@unittest.skipUnless(torch.cuda.is_available(), "Local CUDA integration test")
class SmokeIntegration(unittest.TestCase):
    def test_supplementary_paths_on_smoke_data(self):
        require_cuda()
        data = MNIST(smoke=True).cuda()
        with self.assertRaises(ValueError):
            Experiment(data, 42, RUNS)
        root = SMOKE/("qa_"+now().replace(":","_"))
        suite = Experiment(data, 42, root)
        base = suite.run("EXP02")
        dist = suite.run("EXP03")
        compare_students(base, dist)
        self.assertEqual(suite.run("EXP03", 800, 20), dist)
        self.assertEqual(suite.run("EXP03", 30, 2)["config"]["width"], 30)
        for job in ("EXP05", "EXP06"):
            result = suite.run(job)
            self.assertEqual(result["init_sha256"], base["init_sha256"])
            self.assertEqual(result["config"]["train_count"], len(subset(data.y, job)))
            self.assertEqual(result["config"]["teacher_sha256"], dist["config"]["teacher_sha256"])
            pred = load_pt(suite.folder/job/"predictions.pt")
            self.assertEqual(result["adjusted"], evaluate(calibrate(pred["logits"], job), data.ty))
        del data, suite
        benchmark(42, root=root, warmup=3, repeats=5)
        rows = read(root/"seed42"/"EXP08"/"result.json")["rows"]
        self.assertEqual(rows[1]["weight_bytes"], rows[2]["weight_bytes"])
        self.assertTrue(all(r["median_ms"]>0 for r in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
