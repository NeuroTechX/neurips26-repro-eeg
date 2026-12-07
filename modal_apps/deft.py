"""DEFT (arXiv 2610.14497) on Modal: data preparation and the CBraMod training arms.

Run from the repository root:
    modal run -m modal_apps.deft::hello
    modal run -m modal_apps.deft::prepare
    modal run -m modal_apps.deft::smoke
    modal run --detach -m modal_apps.deft::core

Upstream scripts are run unmodified. The only edits are made to a temporary copy of
CBraMod/scripts/train_main.sh: its dataset list is cut down to the one dataset asked for, and,
for smoke tests and the random-init control, one flag is changed. Both are recorded per run.
"""
from __future__ import annotations

import modal

from modal_apps.common import (CKPT, DEFT_REPO, DEFT_SHA, GPU, LMDB, MNT, RAW, RUNS, VOL,
                               clone_at, gpu_name, run_logged, write_json)

SRC = "/opt/DEFT"
CBRAMOD = f"{SRC}/CBraMod"
CBRAMOD_CKPT = f"{CKPT}/cbramod/pretrained_weights.pth"

# dataset key in train_main.sh -> (LMDB directory under EEG_PROCESSED_ROOT, preprocessing script)
DATASETS = {
    "BCIC-IV-2a": ("MI_BCI_IV_2a/processed_average", "preprocessing/preprocessing_bciciv2a.py"),
    "MentalArithmetic": ("STR_MentalArithmetic/processed_average", "preprocessing/preprocessing_stress.py"),
}
# MentalArith rebuilt with person-level subject ids (see prepare_person_ids)
PERSON_REL = "STR_MentalArithmetic/processed_person_ids"
# our arm name -> MODE in train_main.sh
ARMS = {"generic_adapter": "baseline", "deft": "deft"}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "wget", "unzip")
    .pip_install("torch==2.5.1", "torchvision==0.20.1")
    .pip_install("einops", "h5py", "lmdb", "matplotlib", "mne", "numpy<2.3", "openpyxl", "pandas",
                 "ptflops", "pyEDFlib", "scikit_learn", "scipy", "torchinfo", "tqdm", "umap_learn",
                 "wandb", "huggingface_hub")
    .run_commands(clone_at(DEFT_REPO, DEFT_SHA, SRC))
    .env({"WANDB_MODE": "disabled", "EEG_DATASET_ROOT": RAW, "EEG_PROCESSED_ROOT": LMDB})
)

app = modal.App("repro-eeg-deft", image=image)


@app.function(gpu=GPU, timeout=600)
def hello() -> str:
    import subprocess

    import torch

    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    return f"torch {torch.__version__} cuda={torch.cuda.is_available()} gpu={gpu_name()}\n{smi}"


@app.function(volumes={MNT: VOL}, timeout=3600, cpu=4, memory=8192)
def prepare(force: bool = False) -> dict:
    """Download raw data and the CBraMod checkpoint, then run upstream preprocessing into LMDB."""
    import os
    import pickle
    from collections import Counter
    from pathlib import Path

    import lmdb

    log = f"{RUNS}/deft/prepare.log"
    report: dict = {}

    # --- CBraMod checkpoint (Apache-2.0, hf.co/weighting666/CBraMod)
    if not Path(CBRAMOD_CKPT).exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download("weighting666/CBraMod", "pretrained_weights.pth",
                        local_dir=str(Path(CBRAMOD_CKPT).parent))
    report["cbramod_ckpt_bytes"] = Path(CBRAMOD_CKPT).stat().st_size

    # --- BCIC-IV-2a (BNCI 2014-001), the .mat release the upstream script reads
    d2a = Path(f"{RAW}/MI_BCI_IV_2a/MI_BCIC_IV2a_mat")
    d2a.mkdir(parents=True, exist_ok=True)
    for s in range(1, 10):
        for sess in "TE":
            f = d2a / f"A0{s}{sess}.mat"
            if not f.exists():
                run_logged(["wget", "-q", "-O", str(f),
                            f"https://bnci-horizon-2020.eu/database/data-sets/001-2014/A0{s}{sess}.mat"], log)

    # --- PhysioNet "EEG During Mental Arithmetic Tasks" 1.0.0
    dma = Path(f"{RAW}/STR_01_MentalArithmetic")
    if not (dma / "eeg-during-mental-arithmetic-tasks-1.0.0").exists():
        dma.mkdir(parents=True, exist_ok=True)
        z = dma / "eegmat.zip"
        run_logged(["wget", "-q", "-O", str(z),
                    "https://physionet.org/static/published-projects/eegmat/"
                    "eeg-during-mental-arithmetic-tasks-1.0.0.zip"], log)
        run_logged(["unzip", "-q", "-o", str(z), "-d", str(dma)], log)
        z.unlink()
    VOL.commit()

    # --- upstream preprocessing, then check what it produced
    for name, (rel, script) in DATASETS.items():
        db_dir = Path(LMDB) / rel
        done = db_dir / "DONE"
        if force and db_dir.exists():
            import shutil

            shutil.rmtree(db_dir)
        if not done.exists():
            run_logged(["python", script], log, cwd=CBRAMOD)
            done.write_text(DEFT_SHA)
        env = lmdb.open(str(db_dir), readonly=True, lock=False)
        with env.begin() as txn:
            keys = pickle.loads(txn.get(b"__keys__"))
            counts = {k: len(v) for k, v in keys.items()}
            subjects = {}
            shape = None
            for split, ks in keys.items():
                subs = Counter()
                for k in ks:
                    rec = pickle.loads(txn.get(k.encode()))
                    # mental arithmetic stores the file stem ("Subject00_1"); the subject is its prefix
                    subs[str(rec["subject"]).split("_")[0]] += 1
                    shape = tuple(rec["sample"].shape)
                subjects[split] = sorted(subs)
        env.close()
        overlap = (set(subjects["train"]) & set(subjects["test"])) | (set(subjects["val"]) & set(subjects["test"])) \
            | (set(subjects["train"]) & set(subjects["val"]))
        report[name] = {"samples": counts, "sample_shape": shape, "subjects": subjects,
                        "subject_overlap": sorted(overlap)}
        assert not overlap, f"{name}: subjects shared between splits: {overlap}"
    write_json(f"{RUNS}/deft/prepare.json", report)
    VOL.commit()
    return report


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=4 * 3600, cpu=8, memory=16384)
def train(dataset: str, arm: str, seed: int, smoke: bool = False, random_init: bool = False,
          subject_samples: int = 0, person_ids: bool = False) -> dict:
    """One run of upstream train_main.sh for one dataset, arm and seed."""
    import json
    import re
    import time
    from pathlib import Path

    assert dataset in DATASETS and arm in ARMS
    VOL.reload()
    tag = (("smoke-" if smoke else "") + ("randinit-" if random_init else "")
           + (f"ss{subject_samples}-" if subject_samples else "") + ("person-" if person_ids else "") + arm)
    out_root = f"{RUNS}/deft/{tag}"
    variant = ARMS[arm]
    run_dir = Path(out_root) / "CBraMod" / variant / dataset / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "log.txt"

    # A filtered copy of the upstream launcher: keep only this dataset's line in its dataset list.
    src = Path(f"{CBRAMOD}/scripts/train_main.sh").read_text()
    edits = []
    keep = []
    for line in src.splitlines():
        if re.match(r"^[A-Za-z0-9-]+\|[A-Za-z0-9_]+\|", line) and not line.startswith(dataset + "|"):
            continue
        keep.append(line)
    script = "\n".join(keep) + "\n"
    assert script.count(f"\n{dataset}|") == 1, "dataset line not found in train_main.sh"
    edits.append(f"dataset list reduced to {dataset}")
    if smoke:
        assert "--epochs 20" in script
        script = script.replace("--epochs 20", "--epochs 1")
        edits.append("--epochs 20 -> 1 (smoke test)")
    if random_init:
        assert "  --use_pretrained_weights\n" in script
        # Removing the flag is not enough: upstream defaults it to True.
        script = script.replace("  --use_pretrained_weights\n", "  --no-use_pretrained_weights\n")
        edits.append("--use_pretrained_weights -> --no-use_pretrained_weights (random-init backbone control)")
    if subject_samples:
        # The paper states a subject-balanced sampler; the released launcher leaves it off (default 0).
        assert "  --data_backend disentangle\n" in script
        script = script.replace("  --data_backend disentangle\n",
                                f"  --data_backend disentangle\n  --subject_samples {subject_samples}\n")
        edits.append(f"--subject_samples {subject_samples} added (subject-balanced sampler on)")
    if person_ids:
        assert dataset == "MentalArithmetic" and PERSON_REL.split("/")[-1] != "processed_average"
        assert "STR_MentalArithmetic/processed_average" in script
        script = script.replace("STR_MentalArithmetic/processed_average", PERSON_REL)
        edits.append("MentalArith LMDB rebuilt with one subject id per person (not per recording)")
    one = Path(f"{CBRAMOD}/scripts/_one_{dataset}_{arm}_{seed}.sh")
    one.write_text(script)

    start = time.time()
    wall = run_logged(["bash", str(one)], log, cwd=CBRAMOD, env={
        "DATA_ROOT": LMDB, "OUTPUT_ROOT": out_root, "CBRAMOD_CKPT": CBRAMOD_CKPT,
        "SEEDS": str(seed), "MODE": variant, "GPU": "0", "PYTHON": "python"})
    loaded = "load_state_dict(torch.load(param.foundation_dir" in log.read_text()
    assert loaded != random_init, f"random_init={random_init} but pretrained weights loaded={loaded}"
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    metrics = {
        "paper": "deft", "dataset": dataset, "arm": arm, "upstream_mode": variant, "seed": seed,
        "smoke": smoke, "random_init": random_init, "subject_samples": subject_samples,
        "person_ids": person_ids, "tag": tag, "launcher_edits": edits,
        "pretrained_weights_loaded": loaded,
        "upstream_sha": DEFT_SHA, "gpu": gpu_name(), "wall_seconds": round(wall, 1),
        "started_unix": int(start),
        "select_best_by": summary.get("select_best_by"),
        "best_epoch": summary.get("best_epoch"),
        "best_val_acc": summary.get("best_val_acc"),
        "best_test_acc": summary.get("best_test_acc"),
        "test_at_best": summary.get("test_at_best"),
        "val_at_best": summary.get("val_at_best"),
        "last_test": summary.get("last_test"),
        "summary_found": summary_path.exists(),
    }
    write_json(run_dir / "metrics.json", metrics)
    # checkpoints are large and are derivatives of weights we may not redistribute
    for p in list(run_dir.rglob("*.pth")) + list(run_dir.rglob("*.pt")):
        p.unlink()
    VOL.commit()
    return metrics


@app.function(volumes={MNT: VOL}, timeout=1800, cpu=4, memory=8192)
def prepare_person_ids() -> dict:
    """Rebuild the MentalArith LMDB with subject = person ("Subject00"), not recording ("Subject00_1").

    Runs a patched copy of the upstream script: two string edits, nothing else.
    """
    import pickle
    from pathlib import Path

    import lmdb

    VOL.reload()
    out = Path(LMDB) / PERSON_REL
    if not (out / "DONE").exists():
        src = Path(f"{CBRAMOD}/preprocessing/preprocessing_stress.py").read_text()
        a = "'subject': file[:-4],"
        b = '"STR_MentalArithmetic", "processed_average"'
        assert src.count(a) == 1 and src.count(b) == 1
        src = src.replace(a, "'subject': file[:-4].split('_')[0],").replace(
            b, '"STR_MentalArithmetic", "processed_person_ids"')
        patched = Path(f"{CBRAMOD}/preprocessing/_stress_person_ids.py")
        patched.write_text(src)
        run_logged(["python", str(patched)], f"{RUNS}/deft/prepare_person_ids.log", cwd=CBRAMOD)
        (out / "DONE").write_text(DEFT_SHA)
    env = lmdb.open(str(out), readonly=True, lock=False)
    with env.begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__"))
        subs = {k: sorted({pickle.loads(txn.get(x.encode()))["subject"] for x in v}) for k, v in keys.items()}
    env.close()
    rep = {"samples": {k: len(v) for k, v in keys.items()}, "n_subject_ids": {k: len(v) for k, v in subs.items()}}
    write_json(f"{RUNS}/deft/prepare_person_ids.json", rep)
    VOL.commit()
    return rep


def _show(results):
    for m in results:
        print(m["tag"], m["dataset"], m["seed"], round(m["test_at_best"]["acc"], 4), f"{m['wall_seconds']}s")


@app.local_entrypoint()
def sampler(ks: str = "2,4,8", seeds: str = "0,1,2"):
    """Both arms with the subject-balanced sampler on, as the paper describes."""
    jobs = [(d, a, int(s), False, False, int(k), False)
            for k in ks.split(",") for d in DATASETS for a in ARMS for s in seeds.split(",")]
    _show(train.starmap(jobs))


@app.local_entrypoint()
def person(ks: str = "0,4", seeds: str = "0,1,2"):
    """MentalArith with one subject id per person."""
    print(prepare_person_ids.remote())
    jobs = [("MentalArithmetic", a, int(s), False, False, int(k), True)
            for k in ks.split(",") for a in ARMS for s in seeds.split(",")]
    _show(train.starmap(jobs))


@app.local_entrypoint()
def prep(force: bool = False):
    """Prepare data on the Volume and print the split report."""
    import json

    print(hello.remote().splitlines()[0])
    print(json.dumps(prepare.remote(force), indent=1))


@app.local_entrypoint()
def smoke():
    """One epoch of each arm on each dataset, to prove the path end to end."""
    jobs = [(d, a, 0, True, False) for d in DATASETS for a in ARMS]
    for m in train.starmap(jobs):
        print(m["dataset"], m["arm"], "summary_found=", m["summary_found"],
              "test_at_best=", m["test_at_best"], f"{m['wall_seconds']}s")


@app.local_entrypoint()
def core(seeds: str = "0,1,2"):
    """The claim as released: Generic Adapter vs DEFT, both datasets."""
    _show(train.starmap([(d, a, int(s), False, False) for d in DATASETS for a in ARMS for s in seeds.split(",")]))


@app.local_entrypoint()
def randinit(seeds: str = "0,1,2"):
    """Control: the same two arms with a randomly initialised CBraMod backbone."""
    _show(train.starmap([(d, a, int(s), False, True) for d in DATASETS for a in ARMS for s in seeds.split(",")]))

# dataset key -> (dataset_name, num classes, classifier), copied from the dataset list in train_main.sh
VANILLA = {"BCIC-IV-2a": ("MI_BCI_IV_2a", 4, "all_patch_reps"),
           "MentalArithmetic": ("STR_MentalArithmetic", 2, "all_patch_reps")}


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=4 * 3600, cpu=8, memory=16384)
def train_vanilla(dataset: str, seed: int, smoke: bool = False) -> dict:
    """Vanilla fine-tuning (backbone + head): finetune_v7.py with --data_backend standard.

    Upstream ships no launcher for this arm. The command is RECONSTRUCTED: the shared
    hyperparameters of train_main.sh, minus the options the standard backend rejects. The standard
    backend picks its epoch on validation kappa (multiclass) with the original CBraMod Trainer.
    """
    import re
    import time
    from pathlib import Path

    VOL.reload()
    name, ncls, clf = VANILLA[dataset]
    tag = ("smoke-" if smoke else "") + "vanilla"
    run_dir = Path(f"{RUNS}/deft/{tag}/CBraMod/vanilla/{dataset}/seed{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "log.txt"
    cmd = ["python", "finetune_v7.py", "--data_backend", "standard", "--cuda", "0",
           "--epochs", "1" if smoke else "20", "--batch_size", "64", "--num_workers", "8",
           "--lr", "1e-4", "--weight_decay", "0.05", "--optimizer", "AdamW", "--dropout", "0.1",
           "--label_smoothing", "0.1", "--multi_lr", "--no-frozen", "--use_pretrained_weights",
           "--foundation_dir", CBRAMOD_CKPT, "--seed", str(seed),
           "--downstream_dataset", dataset, "--dataset_name", name,
           "--datasets_dir", f"{LMDB}/{DATASETS[dataset][0]}", "--num_of_classes", str(ncls),
           "--classifier", clf, "--model_dir", str(run_dir)]
    start = time.time()
    wall = run_logged(cmd, log, cwd=CBRAMOD)
    text = log.read_text()
    m = re.findall(r"Test Evaluation: acc: ([0-9.]+), (\w+): ([0-9.]+), (\w+): ([0-9.]+)", text)
    assert m, "no 'Test Evaluation' line in the log"
    acc, k1, v1, k2, v2 = m[-1]
    metrics = {
        "paper": "deft", "dataset": dataset, "arm": "vanilla", "tag": tag, "seed": seed, "smoke": smoke,
        "random_init": False, "upstream_sha": DEFT_SHA, "gpu": gpu_name(), "wall_seconds": round(wall, 1),
        "started_unix": int(start), "command": cmd, "reconstructed_command": True,
        "pretrained_weights_loaded": "load_state_dict(torch.load(param.foundation_dir" in text,
        "test_at_best": {"acc": float(acc), k1: float(v1), k2: float(v2)},
    }
    write_json(run_dir / "metrics.json", metrics)
    for p in list(run_dir.rglob("*.pth")) + list(run_dir.rglob("*.pt")):
        p.unlink()
    VOL.commit()
    return metrics


@app.function(volumes={MNT: VOL}, timeout=1800)
def clean_checkpoints() -> int:
    """Delete model checkpoints left on the Volume by earlier runs."""
    from pathlib import Path

    VOL.reload()
    n = 0
    for pat in ("*.pt", "*.pth"):
        for p in Path(f"{RUNS}").rglob(pat):
            p.unlink()
            n += 1
    VOL.commit()
    return n


@app.local_entrypoint()
def vanilla(seeds: str = "0,1,2,3,4,5,6,7", smoke: bool = False):
    """Vanilla fine-tuning on both datasets, then remove stale checkpoints from the Volume."""
    _show(train_vanilla.starmap([(d, int(s), smoke) for d in VANILLA for s in seeds.split(",")]))
    print("checkpoints removed from the Volume:", clean_checkpoints.remote())


# --- Subject rotation on BCIC-IV-2a -------------------------------------------------------------
# The paper's split tests on two people (A08, A09). Rotation r keeps the 5/2/2 structure and the
# upstream samples, and moves the split around the nine subjects: test = subjects r and r+1,
# validation = r+2 and r+3 (mod 9), training = the other five. Every subject is tested twice.
ROT_SUBJECTS = [f"A0{i}" for i in range(1, 10)]


def rotation_split(r: int) -> dict:
    pick = lambda offs: [ROT_SUBJECTS[(r + o) % 9] for o in offs]  # noqa: E731
    return {"test": pick((0, 1)), "val": pick((2, 3)), "train": pick((4, 5, 6, 7, 8))}


def _build_rotation(r: int) -> tuple[str, dict]:
    """Copy the upstream BCIC-IV-2a LMDB to local disk with `__keys__` regrouped for rotation r."""
    import pickle
    from pathlib import Path

    import lmdb

    rel = DATASETS["BCIC-IV-2a"][0]
    root = f"/tmp/rot{r}"
    dst_dir = Path(root) / rel
    dst_dir.mkdir(parents=True, exist_ok=True)
    split = rotation_split(r)
    where = {s: k for k, subs in split.items() for s in subs}
    src = lmdb.open(str(Path(LMDB) / rel), readonly=True, lock=False)
    dst = lmdb.open(str(dst_dir), map_size=1610612736)
    keys = {"train": [], "val": [], "test": []}
    with src.begin() as rtxn:
        old = pickle.loads(rtxn.get(b"__keys__"))
        # upstream key order (subject by subject, session, run, trial) is kept inside each split
        with dst.begin(write=True) as wtxn:
            for k in sorted(k for ks in old.values() for k in ks):
                raw = rtxn.get(k.encode())
                keys[where[str(pickle.loads(raw)["subject"])]].append(k)
                wtxn.put(k.encode(), raw)
            wtxn.put(b"__keys__", pickle.dumps(keys))
    src.close()
    dst.close()
    assert sum(len(v) for v in keys.values()) == sum(len(v) for v in old.values())
    return root, {"subjects": split, "samples": {k: len(v) for k, v in keys.items()}}


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=4 * 3600, cpu=8, memory=16384)
def train_rotation(rotation: int, arm: str, seed: int, smoke: bool = False) -> dict:
    """One BCIC-IV-2a run on rotation `rotation`; arm is generic_adapter, deft or vanilla."""
    import json
    import re
    import time
    from pathlib import Path

    dataset = "BCIC-IV-2a"
    assert 0 <= rotation < 9 and arm in (*ARMS, "vanilla")
    VOL.reload()
    root, split = _build_rotation(rotation)
    tag = ("smoke-" if smoke else "") + f"rot{rotation}-{arm}"
    out_root = f"{RUNS}/deft/{tag}"
    variant = ARMS.get(arm, "vanilla")
    run_dir = Path(out_root) / "CBraMod" / variant / dataset / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "log.txt"
    base = {"paper": "deft", "dataset": dataset, "arm": arm, "seed": seed, "smoke": smoke,
            "random_init": False, "tag": tag, "rotation": rotation, "split": split,
            "upstream_sha": DEFT_SHA, "gpu": gpu_name(), "started_unix": int(time.time())}
    if arm == "vanilla":
        name, ncls, clf = VANILLA[dataset]
        cmd = ["python", "finetune_v7.py", "--data_backend", "standard", "--cuda", "0",
               "--epochs", "1" if smoke else "20", "--batch_size", "64", "--num_workers", "8",
               "--lr", "1e-4", "--weight_decay", "0.05", "--optimizer", "AdamW", "--dropout", "0.1",
               "--label_smoothing", "0.1", "--multi_lr", "--no-frozen", "--use_pretrained_weights",
               "--foundation_dir", CBRAMOD_CKPT, "--seed", str(seed),
               "--downstream_dataset", dataset, "--dataset_name", name,
               "--datasets_dir", f"{root}/{DATASETS[dataset][0]}", "--num_of_classes", str(ncls),
               "--classifier", clf, "--model_dir", str(run_dir)]
        wall = run_logged(cmd, log, cwd=CBRAMOD)
        text = log.read_text()
        m = re.findall(r"Test Evaluation: acc: ([0-9.]+), (\w+): ([0-9.]+), (\w+): ([0-9.]+)", text)
        assert m, "no 'Test Evaluation' line in the log"
        acc, k1, v1, k2, v2 = m[-1]
        metrics = {**base, "wall_seconds": round(wall, 1), "command": cmd, "reconstructed_command": True,
                   "pretrained_weights_loaded": "load_state_dict(torch.load(param.foundation_dir" in text,
                   "test_at_best": {"acc": float(acc), k1: float(v1), k2: float(v2)}}
    else:
        src = Path(f"{CBRAMOD}/scripts/train_main.sh").read_text()
        keep = [ln for ln in src.splitlines()
                if not re.match(r"^[A-Za-z0-9-]+\|[A-Za-z0-9_]+\|", ln) or ln.startswith(dataset + "|")]
        script = "\n".join(keep) + "\n"
        assert script.count(f"\n{dataset}|") == 1
        edits = [f"dataset list reduced to {dataset}",
                 f"DATA_ROOT points at a copy of the upstream LMDB regrouped for rotation {rotation}"]
        if smoke:
            assert "--epochs 20" in script
            script = script.replace("--epochs 20", "--epochs 1")
            edits.append("--epochs 20 -> 1 (smoke test)")
        one = Path(f"{CBRAMOD}/scripts/_rot{rotation}_{arm}_{seed}.sh")
        one.write_text(script)
        wall = run_logged(["bash", str(one)], log, cwd=CBRAMOD, env={
            "DATA_ROOT": root, "OUTPUT_ROOT": out_root, "CBRAMOD_CKPT": CBRAMOD_CKPT,
            "SEEDS": str(seed), "MODE": variant, "GPU": "0", "PYTHON": "python"})
        text = log.read_text()
        assert "load_state_dict(torch.load(param.foundation_dir" in text, "pretrained weights not loaded"
        summary = json.loads((run_dir / "summary.json").read_text())
        assert summary["datasets_dir"].startswith(root), summary["datasets_dir"]
        metrics = {**base, "upstream_mode": variant, "launcher_edits": edits,
                   "pretrained_weights_loaded": True, "wall_seconds": round(wall, 1),
                   "select_best_by": summary.get("select_best_by"), "best_epoch": summary.get("best_epoch"),
                   "best_val_acc": summary.get("best_val_acc"), "best_test_acc": summary.get("best_test_acc"),
                   "test_at_best": summary.get("test_at_best"), "val_at_best": summary.get("val_at_best"),
                   "last_test": summary.get("last_test"), "summary_found": True}
    write_json(run_dir / "metrics.json", metrics)
    for p in list(run_dir.rglob("*.pth")) + list(run_dir.rglob("*.pt")):
        p.unlink()
    VOL.commit()
    return metrics


@app.local_entrypoint()
def rotation(seeds: str = "0,1,2", rotations: str = "0,1,2,3,4,5,6,7,8",
             arms: str = "generic_adapter,deft,vanilla", smoke: bool = False):
    """BCIC-IV-2a with the test subjects rotated over all nine people."""
    jobs = [(int(r), a, int(s), smoke) for r in rotations.split(",") for a in arms.split(",")
            for s in seeds.split(",")]
    for m in train_rotation.starmap(jobs, return_exceptions=True):
        if isinstance(m, Exception):
            print("FAILED:", repr(m)[:300])
        else:
            print(m["tag"], m["seed"], m["split"]["subjects"]["test"], round(m["test_at_best"]["acc"], 4),
                  f"{m['wall_seconds']}s")
