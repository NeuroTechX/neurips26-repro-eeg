"""MAGE (arXiv 2611.09928) on Modal: PhysioNet-MI with the released frozen checkpoint.

    modal run -m modal_apps.mage::prep
    modal run -m modal_apps.mage::smoke
    modal run -m modal_apps.mage::core

The repository ships launchers for FACED and Sleep-EDFx only. The PhysioNet-MI command below is
RECONSTRUCTED from train_faced_multi_scale.sh, changing only what the dataset requires
(task, paths, 64 input channels, 4 s at 200 Hz = 800 samples). Treat results accordingly.
"""
from __future__ import annotations

import modal

from modal_apps.common import (GPU, LMDB, MAGE_REPO, MAGE_SHA, MNT, RAW, RUNS, VOL, clone_at,
                               gpu_name, run_logged, write_json)

SRC = "/opt/MAGE"
PHYSIO_RAW = f"{RAW}/eegmmidb"
PHYSIO_LMDB = f"{LMDB}/MAGE_PhysioMI"

image = (
    modal.Image.debian_slim(python_version="3.10")  # upstream pins 3.9; Modal no longer builds it
    .apt_install("git", "wget", "unzip")
    .pip_install("torch==2.1.2", "torchvision==0.16.2", "torchaudio==2.1.2",
                 index_url="https://download.pytorch.org/whl/cu118")
    .pip_install("setuptools<81", "numpy==1.26.*", "scipy==1.11.*", "pandas==1.5.3",
                 "scikit-learn==1.4.*", "h5py", "matplotlib==3.9.*", "pyyaml", "tqdm",
                 "pytorch-lightning==2.5.3", "torchmetrics==1.8.2", "pyhealth==1.1.6", "lmdb==1.7.5",
                 "braindecode==0.8.1", "einops==0.8.1", "mne==1.8.0", "timm==1.0.19",
                 "tensorboard==2.20.0")
    .run_commands(clone_at(MAGE_REPO, MAGE_SHA, SRC))
)

app = modal.App("repro-eeg-mage", image=image)


@app.function(volumes={MNT: VOL}, timeout=3 * 3600, cpu=8, memory=16384)
def prepare() -> dict:
    """Download eegmmidb 1.0.0 and run the upstream PhysioNet-MI preprocessing at 200 Hz."""
    import pickle
    from collections import Counter
    from pathlib import Path

    import lmdb

    VOL.reload()
    log = f"{RUNS}/mage/prepare.log"
    files = Path(PHYSIO_RAW) / "files"
    if not (files / "S109").exists():
        Path(PHYSIO_RAW).mkdir(parents=True, exist_ok=True)
        z = Path(PHYSIO_RAW) / "eegmmidb.zip"
        run_logged(["wget", "-q", "-O", str(z),
                    "https://physionet.org/static/published-projects/eegmmidb/"
                    "eeg-motor-movementimagery-dataset-1.0.0.zip"], log)
        run_logged(["unzip", "-q", "-o", str(z), "-d", PHYSIO_RAW], log)
        z.unlink()
        # the archive unpacks to <name>/files/S001...; expose it as eegmmidb/files
        inner = next(Path(PHYSIO_RAW).glob("*/files"), None) or next(Path(PHYSIO_RAW).glob("*/S001"), None)
        assert inner is not None, f"unexpected archive layout: {sorted(p.name for p in Path(PHYSIO_RAW).iterdir())}"
        src = inner if inner.name == "files" else inner.parent
        if src != files:
            src.rename(files)
        VOL.commit()
    done = Path(PHYSIO_LMDB) / "DONE"
    if not done.exists():
        run_logged(["python", "preprocessing/downstream/prepare_physiomi.py", "--root_dir", str(files),
                    "--out_db", PHYSIO_LMDB, "--fs", "200"], log, cwd=SRC)
        done.write_text(MAGE_SHA)
    env = lmdb.open(PHYSIO_LMDB, readonly=True, lock=False)
    with env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))
        allk = [k for v in keys.values() for k in v]
        rec = pickle.loads(txn.get(allk[0].encode()))
        labels = Counter(int(pickle.loads(txn.get(k.encode()))["label"]) for k in allk[::7])
    env.close()
    subjects = sorted({k.split("R", 1)[0] for k in allk})
    rep = {"n_samples": len(allk), "buckets": {k: len(v) for k, v in keys.items()},
           "n_subjects": len(subjects), "first_subject": subjects[0], "last_subject": subjects[-1],
           "missing_subjects": sorted(set(f"S{i:03d}" for i in range(1, 110)) - set(subjects)),
           "sample_shape": list(rec["sample"].shape), "labels_in_1_of_7_sample": dict(labels)}
    write_json(f"{RUNS}/mage/prepare.json", rep)
    VOL.commit()
    return rep


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=6 * 3600, cpu=8, memory=24576)
def train(seed: int, arm: str = "pretrained", epochs: int = 50) -> dict:
    """All four validation rotations with the fixed test fold, one seed."""
    import csv
    import time
    from pathlib import Path

    assert arm in ("pretrained", "random_init")
    VOL.reload()
    tag = arm if epochs == 50 else f"smoke-{arm}"
    out = Path(f"{RUNS}/mage/{tag}/seed{seed}")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.txt"
    cmd = ["python", "downstream/run_downstream_full.py",
           "--task", "PhysioMI", "--scheme", "mage", "--tag", "custom_64d_6L",
           "--pretrain_ckpt", "ckpts/mage.ckpt", "--epoch_select", "best",
           "--batch_size", "64", "--epochs", str(epochs),
           "--max_lr_head", "1e-3", "--max_lr_enc", "1e-4", "--num_workers", "8",
           "--seq_len", "800", "--devices", "0", "--freeze_encoder",
           "--mage_patch_sizes", "50", "100", "200", "--mage_k_temporal", "3",
           "--mage_temporal_extra_convs", "2", "--mage_use_spectral", "--mage_use_channel_attn",
           "--mage_aggregator_hidden_dim", "32", "--mage_use_frequency",
           "--mage_aggregator_freq_dim", "16", "--mage_no_inter_attn_enc", "--rope_time",
           "--scale_div", "1.0", "--use_chan_conv", "--chan_max_norm", "1.0",
           "--head_type", "eegpt_probe", "--dropout", "0.5", "--in_chans", "64",
           "--seed", str(seed), "--physiomi_path", PHYSIO_LMDB, "--log_root", str(out),
           "--scale_dropout", "0.3", "--agg_noise_std", "0.3", "--entropy_lambda", "0.0"]
    # upstream defaults load_pretrained to True, so the control must switch it off explicitly
    cmd.append("--load_pretrained" if arm == "pretrained" else "--no-load_pretrained")
    start = time.time()
    wall = run_logged(cmd, log, cwd=SRC)
    rows = []
    for f in out.rglob("summary.csv"):
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    _check_arm(arm, rows)
    for p in list(out.rglob("*.ckpt")) + list(out.rglob("*.pt")) + list(out.rglob("*.pth")):
        p.unlink()
    metrics = {"paper": "mage", "arm": arm, "tag": tag, "seed": seed, "epochs": epochs,
               "upstream_sha": MAGE_SHA, "gpu": gpu_name(), "wall_seconds": round(wall, 1),
               "started_unix": int(start), "command": cmd, "reconstructed_command": True, "rows": rows}
    write_json(out / "metrics.json", metrics)
    VOL.commit()
    return metrics


def _check_arm(arm: str, rows: list) -> None:
    """summary.csv records whether encoder weights were loaded; it must agree with the arm."""
    truthy = {"1", "true", "True"}
    got = {str(r.get("load_pretrained")) in truthy for r in rows if r.get("val_fold_id") != "MEAN"}
    assert got == {arm == "pretrained"}, f"arm={arm} but summary.csv says load_pretrained={got}"


@app.function(volumes={MNT: VOL}, timeout=1800)
def collect() -> list:
    """Build metrics.json for finished runs that lack one (their summary.csv is on the Volume)."""
    import csv
    from pathlib import Path

    VOL.reload()
    out = []
    for arm in ("pretrained", "random_init"):
        for d in sorted(Path(f"{RUNS}/mage/{arm}").glob("seed*")):
            rows = []
            for f in d.rglob("summary.csv"):
                with open(f, newline="") as fh:
                    rows += list(csv.DictReader(fh))
            folds = [r for r in rows if r.get("val_fold_id") != "MEAN"]
            if len(folds) != 4:
                out.append({"tag": arm, "seed": int(d.name[4:]), "rows": [], "wall_seconds": None,
                            "incomplete": f"{len(folds)} of 4 folds"})
                continue
            _check_arm(arm, rows)
            for p in list(d.rglob("*.ckpt")) + list(d.rglob("*.pt")) + list(d.rglob("*.pth")):
                p.unlink()
            m = {"paper": "mage", "arm": arm, "tag": arm, "seed": int(d.name[4:]), "epochs": 50,
                 "upstream_sha": MAGE_SHA, "reconstructed_command": True, "rows": rows,
                 "wall_seconds": None, "collected_after_the_fact": True}
            write_json(d / "metrics.json", m)
            out.append(m)
    VOL.commit()
    return out


@app.local_entrypoint()
def gather():
    res = collect.remote()
    for m in res:
        if m.get("incomplete"):
            print(m["tag"], m["seed"], "INCOMPLETE", m["incomplete"])
    _show([m for m in res if not m.get("incomplete")])


def _show(results):
    for m in results:
        if isinstance(m, Exception):
            print("FAILED:", repr(m)[:300])
            continue
        for r in m["rows"]:
            print(m["tag"], m["seed"], r.get("val_fold_id"), r.get("test_balanced_accuracy"),
                  r.get("test_cohen_kappa"), f"{m['wall_seconds']}s")


@app.local_entrypoint()
def prep():
    import json

    print(json.dumps(prepare.remote(), indent=1))


@app.local_entrypoint()
def smoke():
    _show([train.remote(100, "pretrained", 1)])


@app.local_entrypoint()
def core(seeds: str = "100,101,102"):
    """Released checkpoint and the random-init control, three seeds each."""
    jobs = [(int(s), a, 50) for a in ("pretrained", "random_init") for s in seeds.split(",")]
    _show(train.starmap(jobs))


@app.local_entrypoint()
def rerun(jobs: str = "pretrained:101,pretrained:102,random_init:100,random_init:101,random_init:102"):
    """Run a named list of arm:seed jobs."""
    _show(train.starmap([(int(j.split(":")[1]), j.split(":")[0], 50) for j in jobs.split(",")],
                        return_exceptions=True))
