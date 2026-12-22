"""Isolated fixtures for the extended validator and formal grid."""
import tempfile
import unittest
from pathlib import Path
from common import torch, TMP, read, dump
from models import evaluate, calibrate
from phase2_audit import expected, validate_grid, design, key, recompute
from reporting import grid_report


class PhaseTwoTests(unittest.TestCase):
    def setUp(self):
        self.cfg=expected(42,"EXP03",30,2,"abc")
        self.teacher=dict(config=expected(42,"EXP01"),model_sha256="abc")
        self.item=dict(config=self.cfg,key="GRID_w30_T2",raw=dict(n=10000,errors=150,accuracy_pct=98.5),active_seconds=1.)
        self.y=torch.arange(10000)%10
        self.y[:100:10]=3
        self.pred=dict(labels=self.y.clone(),logits=torch.zeros(10000,10))

    def test_design(self):
        rows=list(design())
        self.assertEqual(len(rows),117)
        self.assertEqual(len({(s,key(e,w,t)) for s,e,w,t in rows}),117)
        self.assertEqual(sum(e=="EXP03" for _,e,_,_ in rows),105)
        self.assertEqual(sum(w is not None for _,_,w,_ in rows),102)

    def test_reject_mismatch(self):
        validate_grid(self.item,self.teacher,42,30,2,"fixture")
        for k,v in dict(alpha=.5,seed=44,teacher_sha256="other",epochs=4,train_count=1024,
                        train_ids_sha256="wrong",scope="smoke",mnist={},temperature=4,width=500).items():
            item=dict(self.item,config={**self.cfg,k:v})
            with self.assertRaisesRegex(ValueError,k):
                validate_grid(item,self.teacher,42,30,2,"fixture")

    def test_optional_separate(self):
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            root=Path(d)
            p=root/"seed42"
            dump(p/"EXP01"/"result.json",self.teacher)
            for t in (2,2.5):
                k=f"GRID_w30_T{t}"
                cfg=dict(self.cfg,temperature=t)
                dump(p/k/"result.json",dict(self.item,config=cfg,key=k))
                dump(p/k/"config.json",cfg)
            grid_report(root,root)
            main=read(root/"grid"/"grid.json")
            self.assertEqual((len(main["aggregate"]),len(main["runs"])),(35,1))
            self.assertEqual(main["runs"][0]["temperature"],2)
            self.assertEqual(read(root/"grid_optional_T2.5"/"grid.json")["runs"][0]["temperature"],2.5)
            self.assertIsNone(main["aggregate"][1]["sample_sd_errors"])

    def test_fixed_corrections(self):
        z=self.pred["logits"]
        z[:,7]=2
        for e in ("EXP05","EXP06"):
            raw,adjusted=recompute(self.pred,self.y,e)
            self.assertEqual(raw,evaluate(z,self.y))
            self.assertEqual(adjusted,evaluate(calibrate(z,e),self.y))
            self.assertNotEqual(raw["confusion"],adjusted["confusion"])
            self.assertTrue((z[:,7]==2).all())

    def test_invalid_labels_logits(self):
        with self.assertRaisesRegex(ValueError,"order"):
            recompute(self.pred,self.y.roll(1),"EXP01")
        self.pred["logits"][0,1]=float("nan")
        with self.assertRaisesRegex(ValueError,"finite"):
            recompute(self.pred,self.y,"EXP01")
        self.pred["logits"]=torch.zeros(10000,9)
        with self.assertRaisesRegex(ValueError,"finite"):
            recompute(self.pred,self.y,"EXP01")
