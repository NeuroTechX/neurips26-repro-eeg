"""CSBrain on MAGE's PhysioNet-MI folds: tables from results/csbrain and results/mage.

    python analysis/csbrain_table.py

Per seed, each number is the mean over the four validation folds of test balanced accuracy /
Cohen's kappa (%), at the epoch with the best validation kappa. The test subjects are the same
for every model within a seed.
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (100, 101, 102)
ARMS = {"pretrained_ft0": "released checkpoint, FT7/FT8 frontal", "pretrained_ft2": "released checkpoint, FT7/FT8 temporal",
        "random_ft0": "random weights"}


def csbrain(tag: str) -> dict:
    out: dict = {}
    for s in SEEDS:
        f = ROOT / f"results/csbrain/{tag}/seed{s}/metrics.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text())["rows"]:
            out.setdefault(r["head"], {}).setdefault(s, []).append((100 * r["test_bacc"], 100 * r["test_kappa"]))
    return {h: {s: (st.mean(b for b, _ in v), st.mean(k for _, k in v)) for s, v in d.items()} for h, d in out.items()}


def mage(arm: str) -> dict:
    out = {}
    for s in SEEDS:
        f = ROOT / f"results/mage/{arm}/seed{s}/metrics.json"
        if f.exists():
            rows = json.loads(f.read_text())["rows"]
            b = [float(r[k]) for r in rows for k in r if k.lower() in ("test_balanced_accuracy", "test_bacc")]
            out[s] = st.mean(x * (100 if max(b) <= 1 else 1) for x in b) if b else None
    return out


def cell(d: dict, s: int) -> str:
    return f"{d[s][0]:.2f} / {d[s][1]:.2f}" if s in d else "—"


def main() -> None:
    print("| CSBrain encoder (frozen) | head | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean B-ACC ± sd over seeds |")
    print("|---|---|" + "---|" * (len(SEEDS) + 1))
    for tag, label in ARMS.items():
        for head, d in sorted(csbrain(tag).items()):
            b = [d[s][0] for s in SEEDS if s in d]
            print(f"| {label} | {head} | " + " | ".join(cell(d, s) for s in SEEDS)
                  + f" | {st.mean(b):.2f} ± {st.stdev(b):.2f} |")
    ft = csbrain("finetune-pretrained_ft0")
    for head, d in ft.items():
        b = [d[s][0] for s in SEEDS if s in d]
        print(f"| released checkpoint, FULLY FINE-TUNED (anchor) | {head} | " + " | ".join(cell(d, s) for s in SEEDS)
              + f" | {st.mean(b):.2f}" + (f" ± {st.stdev(b):.2f}" if len(b) > 1 else "") + " |")


if __name__ == "__main__":
    main()
