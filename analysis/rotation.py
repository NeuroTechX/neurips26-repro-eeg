"""BCIC-IV-2a subject rotation: tables from results/deft/runs/rot*-*.

    python analysis/rotation.py

Each rotation keeps the paper's 5/2/2 subject structure and moves the test pair around the nine
subjects (see modal_apps/deft.py::rotation_split). Runs are paired by (rotation, seed).
"""
from __future__ import annotations

import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("vanilla", "generic_adapter", "deft")
MIN_GAIN = 0.03  # claims/deft.yaml


def load() -> dict:
    runs: dict = defaultdict(dict)  # (rotation, seed) -> arm -> acc
    tests: dict = {}
    for f in sorted((ROOT / "results/deft/runs").glob("rot*-*/**/metrics.json")):
        m = json.loads(f.read_text())
        if m.get("smoke"):
            continue
        runs[(m["rotation"], m["seed"])][m["arm"]] = m["test_at_best"]["acc"]
        tests[m["rotation"]] = "+".join(m["split"]["subjects"]["test"])
    return runs, tests


def boot_ci(by_rot: dict, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean paired difference, resampling rotations (the test sets)."""
    rng = random.Random(seed)
    rots = sorted(by_rot)
    means = []
    for _ in range(n):
        pick = [rng.choice(rots) for _ in rots]
        vals = [x for r in pick for x in by_rot[r]]
        means.append(st.mean(vals))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def main() -> None:
    runs, tests = load()
    rots = sorted(tests)
    print("| rotation | test subjects | seeds | vanilla | Generic Adapter | DEFT | DEFT - GA | DEFT - vanilla |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rots:
        seeds = sorted(s for (rr, s), a in runs.items() if rr == r and all(k in a for k in ARMS))
        if not seeds:
            continue
        mean = {k: st.mean(runs[(r, s)][k] for s in seeds) for k in ARMS}
        print(f"| {r} | {tests[r]} | {len(seeds)} | {mean['vanilla']:.4f} | {mean['generic_adapter']:.4f} | "
              f"{mean['deft']:.4f} | {mean['deft'] - mean['generic_adapter']:+.4f} | "
              f"{mean['deft'] - mean['vanilla']:+.4f} |")
    complete = {k: v for k, v in runs.items() if all(a in v for a in ARMS)}
    print(f"\nComplete (rotation, seed) pairs: {len(complete)}")
    for k in ARMS:
        v = [a[k] for a in complete.values()]
        print(f"  {k}: {st.mean(v):.4f} ± {st.stdev(v):.4f} (sd over all runs)")
    for other in ("generic_adapter", "vanilla"):
        by_rot: dict = defaultdict(list)
        for (r, _s), a in complete.items():
            by_rot[r].append(a["deft"] - a[other])
        diffs = [x for v in by_rot.values() for x in v]
        lo, hi = boot_ci(by_rot)
        rot_means = [st.mean(v) for v in by_rot.values()]
        print(f"\nDEFT - {other}: mean {st.mean(diffs):+.4f}, 95% interval {lo:+.4f} to {hi:+.4f} "
              f"(bootstrap over rotations); DEFT ahead in {sum(x > 0 for x in diffs)}/{len(diffs)} runs "
              f"and in {sum(x > 0 for x in rot_means)}/{len(rot_means)} rotations")
        if other == "generic_adapter":
            print(f"  claim criterion (gain >= {MIN_GAIN}): {'met' if st.mean(diffs) >= MIN_GAIN else 'not met'}")


if __name__ == "__main__":
    main()
