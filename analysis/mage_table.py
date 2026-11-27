"""MAGE PhysioNet-MI table from results/mage.   python analysis/mage_table.py"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = {}
for f in sorted((ROOT / "results/mage").rglob("metrics.json")):
    m = json.loads(f.read_text())
    folds = [r for r in m["rows"] if r["val_fold_id"] != "MEAN"]
    rows[(m["arm"], m["seed"])] = (100 * st.mean(float(r["test_balanced_accuracy"]) for r in folds),
                                   100 * st.mean(float(r["test_cohen_kappa"]) for r in folds),
                                   100 * st.stdev(float(r["test_balanced_accuracy"]) for r in folds))
seeds = sorted({s for _, s in rows})
print("| seed (sets the subject folds) | released checkpoint: B-ACC / kappa | random-init encoder: B-ACC / kappa | difference in B-ACC |")
print("|---|---|---|---|")
for s in seeds:
    p, r = rows[("pretrained", s)], rows[("random_init", s)]
    print(f"| {s} | {p[0]:.2f} / {p[1]:.2f} (fold sd {p[2]:.2f}) | {r[0]:.2f} / {r[1]:.2f} (fold sd {r[2]:.2f}) | {p[0] - r[0]:+.2f} |")
pm = [rows[("pretrained", s)][0] for s in seeds]
rm = [rows[("random_init", s)][0] for s in seeds]
pk = [rows[("pretrained", s)][1] for s in seeds]
rk = [rows[("random_init", s)][1] for s in seeds]
print(f"| mean ± sd over seeds | {st.mean(pm):.2f} ± {st.stdev(pm):.2f} / {st.mean(pk):.2f} | "
      f"{st.mean(rm):.2f} ± {st.stdev(rm):.2f} / {st.mean(rk):.2f} | {st.mean(pm) - st.mean(rm):+.2f} |")
