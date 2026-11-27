"""Build the DEFT results table from results/ and apply the claim's falsification criterion.

    python analysis/verdict.py            # prints a Markdown table and a verdict per dataset
"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_GAIN = 0.03  # claims/deft.yaml
REPORTED = {  # paper values as given in the hackathon claim
    "MentalArithmetic": {"deft": (0.7292, 0.0059), "generic_adapter": (0.6597, 0.0371)},
    "BCIC-IV-2a": {"deft": (0.5579, 0.0310), "generic_adapter": (0.4806, 0.0403)},
}


def load(tag_prefix: str = "") -> dict:
    runs: dict = {}
    for f in sorted((ROOT / "results/deft/runs").rglob("metrics.json")):
        m = json.loads(f.read_text())
        if m["smoke"] or (m["random_init"] != bool(tag_prefix)):
            continue
        runs.setdefault(m["dataset"], {}).setdefault(m["arm"], {})[m["seed"]] = m["test_at_best"]["acc"]
    return runs


def main() -> None:
    runs = load()
    print("| dataset | arm | seeds | ours mean ± sd | per seed | paper |")
    print("|---|---|---|---|---|---|")
    for ds, arms in runs.items():
        for arm, by_seed in arms.items():
            v = [by_seed[s] for s in sorted(by_seed)]
            rep = REPORTED[ds][arm]
            print(f"| {ds} | {arm} | {len(v)} | {st.mean(v):.4f} ± {st.stdev(v):.4f} | "
                  f"{', '.join(f'{x:.4f}' for x in v)} | {rep[0]:.4f} ± {rep[1]:.4f} |")
    print()
    for ds, arms in runs.items():
        d, g = arms["deft"], arms["generic_adapter"]
        dv, gv = [d[s] for s in sorted(d)], [g[s] for s in sorted(g)]
        gain = st.mean(dv) - st.mean(gv)
        sd = max(st.stdev(dv), st.stdev(gv))
        paper_gain = REPORTED[ds]["deft"][0] - REPORTED[ds]["generic_adapter"][0]
        ok = gain >= MIN_GAIN and gain > sd
        print(f"{ds}: gain {gain:+.4f} (paper {paper_gain:+.4f}); larger seed sd {sd:.4f}; "
              f"criterion (gain >= {MIN_GAIN} and > seed sd): {'met' if ok else 'NOT met'}")


if __name__ == "__main__":
    main()
