"""Tables from results/deft/runs and the claim's falsification criterion.

    python analysis/verdict.py     # Markdown tables + criterion per configuration
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_GAIN = 0.03  # claims/deft.yaml
PAPER = {"MentalArithmetic": {"deft": 0.7292, "generic_adapter": 0.6597},
         "BCIC-IV-2a": {"deft": 0.5579, "generic_adapter": 0.4806}}
# configuration label -> prefix of the run tag (tag = prefix + arm)
CONFIGS = {"as released (sampler off)": "", "repeat of as released": "repeat-",
           "sampler K=2": "ss2-", "sampler K=4": "ss4-", "sampler K=8": "ss8-",
           "person-level ids": "person-", "person-level ids, sampler K=8": "ss8-person-",
           "random-init backbone": "randinit-"}


def load() -> dict:
    runs: dict = defaultdict(dict)
    for f in sorted((ROOT / "results/deft/runs").rglob("metrics.json")):
        m = json.loads(f.read_text())
        if m.get("smoke"):
            continue
        tag = m.get("tag") or m["arm"]
        runs[(tag, m["dataset"])][m["seed"]] = m["test_at_best"]["acc"]
    return runs


def ms(v):
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f}"


def main() -> None:
    runs = load()
    print("| dataset | configuration | seeds | Generic Adapter | DEFT | gain | wins | criterion |")
    print("|---|---|---|---|---|---|---|---|")
    for ds in ("BCIC-IV-2a", "MentalArithmetic"):
        for label, pre in CONFIGS.items():
            g, d = runs.get((pre + "generic_adapter", ds)), runs.get((pre + "deft", ds))
            if not g or not d:
                continue
            seeds = sorted(set(g) & set(d))
            gv, dv = [g[s] for s in seeds], [d[s] for s in seeds]
            gain = st.mean(dv) - st.mean(gv)
            ok = gain >= MIN_GAIN and gain > max(st.stdev(dv), st.stdev(gv))
            wins = sum(x > y for x, y in zip(dv, gv))
            print(f"| {ds} | {label} | {len(seeds)} | {ms(gv)} | {ms(dv)} | {gain:+.4f} | "
                  f"{wins}/{len(seeds)} | {'met' if ok else 'not met'} |")
        p = PAPER[ds]
        print(f"| {ds} | *paper* | 3 | {p['generic_adapter']:.4f} | {p['deft']:.4f} | "
              f"{p['deft'] - p['generic_adapter']:+.4f} | | |")
    print("\n| dataset | vanilla (ours, 8 seeds) | vanilla (paper) | Generic Adapter (ours) | DEFT (ours) | "
          "DEFT - vanilla (ours) | DEFT - vanilla (paper) |")
    print("|---|---|---|---|---|---|---|")
    for ds, pv in (("BCIC-IV-2a", 0.4630), ("MentalArithmetic", 0.6316)):
        v = list(runs[("vanilla", ds)].values())
        g = list(runs[("generic_adapter", ds)].values())
        d = list(runs[("deft", ds)].values())
        print(f"| {ds} | {ms(v)} | {pv:.4f} | {ms(g)} | {ms(d)} | {st.mean(d) - st.mean(v):+.4f} | "
              f"{PAPER[ds]['deft'] - pv:+.4f} |")
    print("\nSame seed, same configuration, run twice (|difference| in test B-ACC):")
    for ds in ("BCIC-IV-2a", "MentalArithmetic"):
        for arm in ("generic_adapter", "deft"):
            a, b = runs.get((arm, ds), {}), runs.get(("repeat-" + arm, ds), {})
            diffs = [abs(a[s] - b[s]) for s in sorted(set(a) & set(b))]
            if diffs:
                print(f"  {ds} {arm}: " + ", ".join(f"{x:.4f}" for x in diffs))


if __name__ == "__main__":
    main()
