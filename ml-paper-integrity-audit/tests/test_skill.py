#!/usr/bin/env python3
"""Regression tests with planted problems and clean controls. python3 tests/test_skill.py (the RNG test is skipped without numpy)"""
import csv
import random
import statistics as st
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

S = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(S))
sys.dont_write_bytecode = True
from claims_check import count_sets_exist, decimals, mcnemar_best_p  # noqa: E402
from formula_check import check  # noqa: E402
from repo_scan import ast_leads  # noqa: E402

leads = lambda code: {n for n, _ in ast_leads(code, True)}  # noqa: E731


class EvalLogic(unittest.TestCase):
    def test_optimistic_tie_break(self):
        code = ("for pair in votes:\n    if pair[1] < top:\n        break\n    if not rand:\n"
                "        if pair[0] == label[i]:\n            if_right = 1\n            most_label = pair[0]\n")
        self.assertEqual(leads(code), {"ORACLE_METRIC", "PRED_FROM_GOLD"})

    def test_any_and_best_of_k(self):
        self.assertIn("ORACLE_METRIC", leads("ok = any(p == gold for p in preds)"))
        self.assertIn("ORACLE_METRIC", leads("s = max(f1(p, answer) for p in samples)"))
        self.assertIn("ORACLE_METRIC", leads("hit = label in topk_preds"))

    def test_clean_scoring(self):
        self.assertEqual(leads("for p, y in zip(preds, labels):\n    if p == y:\n        correct += 1\n"), set())
        self.assertEqual(leads("acc = sum(p == y for p, y in zip(preds, labels)) / len(labels)"), set())
        self.assertEqual(leads("s = max(f1(pred, r) for r in references)"), set())

    def test_drop_last(self):
        self.assertIn("TEST_DROP_LAST", leads("if flag == 'test':\n    drop_last = True\n"))
        self.assertIn("TEST_DROP_LAST", leads("dl = DataLoader(test_set, batch_size=32, drop_last=True)"))
        self.assertEqual(leads("if flag == 'test':\n    drop_last = False\n"), set())
        self.assertEqual(leads("dl = DataLoader(train_set, drop_last=True)"), set())

    def test_dropped_errors(self):
        self.assertIn("ERROR_DROPPED", leads("for x in items:\n    try:\n        s.append(score(x))\n    except Exception:\n        continue\n"))


class Numbers(unittest.TestCase):
    def test_decimals(self):
        self.assertEqual([decimals(x) for x in ("95.20%", "9.390e-5", "3", "1,000.5", "")], [2, 8, 0, 1, 0])

    def test_grimmer_never_flags_real_data(self):
        rnd = random.Random(0)
        for n, k in ((100, 2), (100, 3), (336, 5), (30, 3)):
            for _ in range(300):
                xs = [min(n, max(0, round(rnd.gauss(.7 * n, .05 * n)))) for _ in range(k)]
                p, sd = round(st.mean(xs) / n * 100, 1) / 100, round(st.stdev(xs) / n * 100, 2) / 100
                self.assertTrue(count_sets_exist(p, sd, n, k, 5e-4, 5e-5), xs)

    def test_grimmer_flags_impossible(self):
        self.assertFalse(count_sets_exist(.7, .001, 100, 2, 5e-4, 5e-5))

    def test_mcnemar_best(self):
        self.assertGreater(mcnemar_best_p(.01, 500), .05)
        self.assertLess(mcnemar_best_p(.02, 500), .05)

    def run_claims(self, rows):
        cols = "claim_id,page,location,method,dataset,split,metric,value,unit,n_eval,runs,pm,setting,quote".split(",")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.csv"
            with f.open("w", newline="") as h:
                w = csv.DictWriter(h, cols)
                w.writeheader()
                w.writerows(rows)
            return subprocess.run([sys.executable, "-I", str(S / "claims_check.py"), str(f)], capture_output=True, text=True, check=True).stdout

    def test_population_sd_accepted(self):  # four runs at 100% and one at 335/336, np.std default
        out = self.run_claims([dict(claim_id="a", metric="accuracy", value="99.94", unit="%", n_eval="336", runs="5", pm="0.12")])
        self.assertNotIn("| M |", out)

    def test_impossible_sd_and_padding(self):
        self.assertIn("| S |", self.run_claims([dict(claim_id="a", metric="accuracy", value="99.0", unit="%", runs="3", pm="5.0")]))
        rows = [dict(claim_id=f"r{i}", location="T1", metric="mse", value=f"{i}.300", runs="3", pm="0.100") for i in range(1, 9)]
        self.assertIn("| Z |", self.run_claims(rows))


class Formulas(unittest.TestCase):
    def ok(self, kind, params, reported=""):
        return check(kind, dict(x.split("=") for x in params.split(";")), reported)[0]

    def test_all(self):
        for kind, params, rep, want in (
                ("pvalue", "stat=t;val=2.20;df=28", ".036", True), ("pvalue", "stat=t;val=2.20;df=28", ".01", False),
                ("pvalue", "stat=chi2;val=3.84;df=1", "0.05", True), ("mcnemar", "b=10;c=2", "0.039", True),
                ("mean", "values=71.2|68.4|90.1", "76.6", True), ("mean", "values=71.2|68.4|90.1", "77.6", False),
                ("best", "values=71.2|73.4|73.1;pick=3", "", False), ("best", "values=3|1|2;pick=2;dir=min", "", True),
                ("ratio", "a=9.39;b=4.1", "2.3", True), ("change", "a=0.0325;b=0.025;pp=1", "0.05", False),
                ("subset", "m=2.400;s=0.191;n=5;ms=2.280;ss=0.122;ns=3", "", True),
                ("subset", "m=10.0;s=0.10;n=5;ms=11.0;ss=0.10;ns=3", "", False),
                ("flops", "params=70e9;tokens=2e12;gpus=8;hours=100;peak=3e14", "", False),
                ("tparams", "layers=12;d=768;vocab=50257", "124e6", True)):
            with self.subTest(kind=kind, params=params):
                self.assertEqual(self.ok(kind, params, rep), want)


class Tools(unittest.TestCase):
    def test_hparams_and_leakage(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "repo").mkdir()
            (d / "repo" / "train.py").write_text("import argparse\np = argparse.ArgumentParser()\np.add_argument('--lr', default=1e-3)\np.add_argument('--batch_size', default=64)\n")
            (d / "p.csv").write_text("name,value,aliases,location\nlearning rate,0.001,lr,T1\nbatch size,32,,T1\nwarmup,100,,T1\n")
            out = subprocess.run([sys.executable, "-I", str(S / "config_dump.py"), str(d / "repo"), "--paper", str(d / "p.csv")], capture_output=True, text=True, check=True).stdout
            for want in ("| match | learning rate", "| mismatch | batch size", "| not found | warmup"):
                self.assertIn(want, out)
            items = [f"this is question number {i} about topic {i * 7} in the data" for i in range(20)]
            (d / "train.txt").write_text("\n".join(items[:15]))
            (d / "test.txt").write_text("\n".join(items[12:]))
            out = subprocess.run([sys.executable, "-I", str(S / "leakage_check.py"), "--train", str(d / "train.txt"), "--test", str(d / "test.txt")], capture_output=True, text=True, check=True).stdout
            self.assertIn("3 / 8 test items", out)


class Baselines(unittest.TestCase):
    def test_flip_and_exact_step(self):
        with tempfile.TemporaryDirectory() as d:
            p, q = Path(d) / "p.csv", Path(d) / "q.csv"
            p.write_text("method,dataset,metric,value,ours\nOurs,D,Hits@1,0.359,1\nA,D,Hits@1,0.333,\nB,D,Hits@1,0.300,\n")
            q.write_text("method,dataset,metric,value\nA,D,Hits@1,43.3%\nB,D,Hits@1,30.0%\n")
            out = subprocess.run([sys.executable, "-I", str(S / "baseline_check.py"), str(p), str(q)], capture_output=True, text=True, check=True).stdout
            self.assertIn("loss/tie → win | differs by exactly 0.1", out)
            self.assertIn("| B | 1 | 0 | 0 | 0 |", out)


class RandomFigures(unittest.TestCase):
    def test_seeded_noise_and_control(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("needs numpy")
        import rng_figure_check as R
        bank = R.Bank(R.SEEDS, ["raw", "ma:5"], True)
        trend = 5 * (1 - np.exp(-np.arange(100) / 20))
        b = bank.search(np.diff(trend + 0.3 * np.random.default_rng(7).standard_normal(300)[50:150]))
        self.assertTrue(R.is_lead(b))
        self.assertEqual((b["seed"], b["offset"]), (7, 50))
        g = np.random.default_rng(987654321)
        for _ in range(20):
            self.assertFalse(R.is_lead(bank.search(np.diff(trend + 0.3 * g.standard_normal(100)))))


def _pdf_curves(path, curves):
    """Write each [(page_no, y_values, (x0, x1, y_lo, y_hi))] as a vector polyline, one page per page_no."""
    import pymupdf
    doc = pymupdf.open()
    pages = {}
    for pg, y, (x0, x1, lo, hi) in curves:
        if pg not in pages:
            pages[pg] = doc.new_page(width=600, height=800)
        page = pages[pg]
        xs = [x0 + (x1 - x0) * i / (len(y) - 1) for i in range(len(y))]
        ymin, ymax = min(y), max(y)
        pts = [pymupdf.Point(x, hi - (v - ymin) / (ymax - ymin + 1e-12) * (hi - lo)) for x, v in zip(xs, y)]
        page.draw_polyline(pts, color=(0, 0, 1), width=0.6)
    doc.save(path)


class CopiedCurves(unittest.TestCase):
    def test_rescaled_copy_and_control(self):
        try:
            import numpy as np
            import pymupdf  # noqa: F401
        except ImportError:
            self.skipTest("needs numpy and pymupdf")
        g = np.random.default_rng(5)
        t = np.arange(80)
        trend = 1 - np.exp(-t / 15)
        a = trend + 0.05 * g.standard_normal(80)
        independent = trend + 0.05 * g.standard_normal(80)
        with tempfile.TemporaryDirectory() as d:
            p1, p2 = Path(d) / "a.pdf", Path(d) / "b.pdf"
            _pdf_curves(p1, [(1, list(a), (60, 300, 100, 300))])
            # the copy is the same data times 0.931, drawn on another axis range; the control has its own noise
            _pdf_curves(p2, [(1, list(0.931 * a), (80, 500, 400, 700)), (2, list(independent), (60, 300, 100, 300))])
            out = subprocess.run([sys.executable, "-I", str(S / "curve_match.py"), str(p1), str(p2)], capture_output=True, text=True, check=True).stdout
            self.assertIn("matches 1", out)
            self.assertIn("a.pdf p1", out)
            self.assertIn("b.pdf p1", out)


def _pdf_text(path, lines):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    for i, line in enumerate(lines):
        page.insert_text((40, 60 + 20 * i), line, fontsize=9)
    doc.save(path)


class CrossPaper(unittest.TestCase):
    def test_shared_rows_and_offsets(self):
        try:
            import pymupdf  # noqa: F401
        except ImportError:
            self.skipTest("needs pymupdf")
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.pdf", Path(d) / "b.pdf"
            _pdf_text(a, ["Ours 71.23 65.40 80.12 77.31 69.90 74.44", "Base 61.20 55.40 70.10 67.30 59.90",
                          "DP 41.20 35.40 50.10 47.30 39.90", "Other 12.31 45.66 78.10 33.33 21.07"])
            _pdf_text(b, ["Method X 71.23 65.40 80.12 77.31 69.90 74.44", "Noise 18.42 27.15 39.90 44.01 51.73"])
            out = subprocess.run([sys.executable, "-I", str(S / "cross_paper_check.py"), str(a), str(b), "--no-images"],
                                 capture_output=True, text=True, check=True).stdout
            self.assertIn("shared between papers: 1", out)
            self.assertIn("every cell differs by exactly 20", out)
            self.assertNotIn("Other 12.31", out.split("Offset-derived")[1])


if __name__ == "__main__":
    unittest.main()
