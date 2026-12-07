"""CSBrain (NeurIPS 2025) as the comparison arm of the MAGE claim: frozen encoder, PhysioNet-MI,
on exactly the subject folds of our MAGE runs.

    modal run -m modal_apps.csbrain::prep     # checkpoint + PhysioNet-MI in CSBrain's input scale
    modal run -m modal_apps.csbrain::feats    # frozen-encoder features, three variants
    modal run -m modal_apps.csbrain::core     # heads on those features, seeds 100-102

The MAGE repository contains no baseline code, and the paper does not give the protocol behind
its CSBrain number, so this arm is OURS, not a rerun of theirs. Choices, all recorded in the
metrics:

- Data: the same 89 subjects, epochs and keys as MAGE's LMDB, but in microvolts / 100 (the scale
  CSBrain was pretrained on; MAGE's LMDB is z-scored per channel, which removes amplitude).
  The pipeline is the one CSBrain's README points to (CBraMod's): 64 channels, average
  reference, 0.3 Hz high-pass, 60 Hz notch, 200 Hz, 4 s epochs.
- Folds: built by MAGE's own functions (taken from its source at the pinned commit) on MAGE's
  LMDB, with the same seeds, test fold 4 and four validation folds. Best epoch by validation kappa.
- Encoder: `models/CSBrain.py` with the released checkpoint, in eval mode, no gradients. The
  released PhysioNet wrapper crashes (FT7/FT8 are in region 2 in one list and region 0 in the
  other; upstream issue #2, unresolved), so both readings are run: `ft0` and `ft2`.
- Control: the same encoder with random weights (`random_ft0`).
- Heads: CSBrain's own 3-layer MLP with its released settings, the same MLP at five times the
  learning rate (upstream's `--multi_lr`), and a linear probe; the MLP and the linear probe also
  with standardised inputs. At MAGE's head learning rate (1e-3) the MLP stays at chance in a
  2-epoch test, so that setting is not run.

Neither repository states a licence; both are cloned at pinned commits and nothing of theirs,
including the checkpoint, is stored in this repository.
"""
from __future__ import annotations

import modal

from modal_apps.common import (CKPT, CSBRAIN_REPO, CSBRAIN_SHA, GPU, LMDB, MAGE_REPO, MAGE_SHA, MNT, RAW,
                               RUNS, VOL, clone_at, gpu_name, write_json)

SRC, MAGE_SRC = "/opt/CSBrain", "/opt/MAGE"
PHYSIO_FILES = f"{RAW}/eegmmidb/files"
MAGE_LMDB = f"{LMDB}/MAGE_PhysioMI"
WORK = f"{MNT}/csbrain"
CSB_CKPT = f"{CKPT}/csbrain/CSBrain.pth"
CSB_CKPT_GDRIVE_ID = "1Z67je1HQhClyG9XER_zJzFMAKSVNmnF0"  # pth/CSBrain.pth, linked from the CSBrain README
VARIANTS = ("pretrained_ft0", "pretrained_ft2", "random_ft0")
# head name -> (kind, learning rate, weight decay, dropout, standardise inputs)
# "std" heads z-score every feature with the training set's mean and sd. Without that the
# random-weight encoder, whose outputs are ~5000 times larger, is not a fair control.
HEADS = {"mlp_released": ("mlp", 5e-5, 0.01, 0.3, False),   # sh/finetune_CSBrain_PhysioNet.sh
         "mlp_lr2.5e-4": ("mlp", 2.5e-4, 0.01, 0.3, False),  # head at 5x, as upstream's --multi_lr sets it
         "linear": ("linear", 1e-3, 0.01, 0.5, False),
         "mlp_released_std": ("mlp", 5e-5, 0.01, 0.3, True),
         "linear_std": ("linear", 1e-3, 0.01, 0.5, True)}
TASKS = ["04", "06", "08", "10", "12", "14"]
CHANNELS = ["Fc5.", "Fc3.", "Fc1.", "Fcz.", "Fc2.", "Fc4.", "Fc6.", "C5..", "C3..", "C1..", "Cz..", "C2..",
            "C4..", "C6..", "Cp5.", "Cp3.", "Cp1.", "Cpz.", "Cp2.", "Cp4.", "Cp6.", "Fp1.", "Fpz.", "Fp2.",
            "Af7.", "Af3.", "Afz.", "Af4.", "Af8.", "F7..", "F5..", "F3..", "F1..", "Fz..", "F2..", "F4..",
            "F6..", "F8..", "Ft7.", "Ft8.", "T7..", "T8..", "T9..", "T10.", "Tp7.", "Tp8.", "P7..", "P5..",
            "P3..", "P1..", "Pz..", "P2..", "P4..", "P6..", "P8..", "Po7.", "Po3.", "Poz.", "Po4.", "Po8.",
            "O1..", "Oz..", "O2..", "Iz.."]

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install("torch==2.1.2", index_url="https://download.pytorch.org/whl/cu118")
    .pip_install("numpy==1.26.*", "scipy==1.11.*", "scikit-learn==1.4.*", "lmdb==1.7.5", "mne==1.8.0",
                 "einops==0.8.1", "threadpoolctl", "matplotlib==3.9.*", "gdown")
    .run_commands(clone_at(CSBRAIN_REPO, CSBRAIN_SHA, SRC), clone_at(MAGE_REPO, MAGE_SHA, MAGE_SRC))
)
app = modal.App("repro-eeg-csbrain", image=image)


def _mage_fold_functions() -> dict:
    """MAGE's own key and fold functions, taken from its source file without importing the package."""
    import ast
    import pickle
    import random
    from pathlib import Path
    from typing import Dict, List, Optional, Tuple

    import lmdb

    want = {"_extract_subject", "_subjects_and_buckets", "_make_5_folds", "_read_all_keys"}
    tree = ast.parse(Path(f"{MAGE_SRC}/downstream/datasets/physiomi_dataset.py").read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want]
    assert {n.name for n in body} == want
    ns = {"lmdb": lmdb, "pickle": pickle, "random": random, "Dict": Dict, "List": List,
          "Optional": Optional, "Tuple": Tuple}
    exec(compile(ast.Module(body=body, type_ignores=[]), "physiomi_dataset.py", "exec"), ns)  # noqa: S102
    return ns


def _split(seed: int, cv: int) -> dict:
    """Subjects of the train/val/test sets, as MAGE's build_subjectwise_split makes them."""
    f = _mage_fold_functions()
    subjects, _ = f["_subjects_and_buckets"](f["_read_all_keys"](MAGE_LMDB))
    folds = f["_make_5_folds"](subjects, seed=seed)
    non_test = [i for i in range(5) if i != 4]
    val_id = non_test[cv]
    return {"test": sorted(folds[4]), "val": sorted(folds[val_id]),
            "train": sorted(s for i in non_test if i != val_id for s in folds[i])}


@app.function(volumes={MNT: VOL}, timeout=3 * 3600, cpu=8, memory=32768)
def prepare() -> dict:
    """Checkpoint onto the Volume; PhysioNet-MI epochs in microvolts for MAGE's 89 subjects."""
    import hashlib
    import pickle
    import subprocess
    from pathlib import Path

    import lmdb
    import mne
    import numpy as np

    VOL.reload()
    mne.set_log_level("ERROR")
    rep: dict = {}
    ck = Path(CSB_CKPT)
    if not ck.exists():
        ck.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gdown", CSB_CKPT_GDRIVE_ID, "-O", str(ck)], check=True)
        VOL.commit()
    rep["checkpoint"] = {"bytes": ck.stat().st_size, "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
                         "source": f"https://drive.google.com/file/d/{CSB_CKPT_GDRIVE_ID}"}

    f = _mage_fold_functions()
    mage_keys = f["_read_all_keys"](MAGE_LMDB)
    subjects, _ = f["_subjects_and_buckets"](mage_keys)
    out = Path(WORK) / "physio_uv.npz"
    if not out.exists():
        xs, ys, keys = [], [], []
        for subj in subjects:
            for task in TASKS:
                raw = mne.io.read_raw_edf(f"{PHYSIO_FILES}/{subj}/{subj}R{task}.edf", preload=True)
                raw.pick_channels(CHANNELS, ordered=True)
                raw.set_eeg_reference(ref_channels="average")
                raw.filter(l_freq=0.3, h_freq=None)
                raw.notch_filter(60)
                raw.resample(200)
                events, event_dict = mne.events_from_annotations(raw)
                epochs = mne.Epochs(raw, events, event_dict, tmin=0, tmax=4.0 - 1.0 / raw.info["sfreq"],
                                    baseline=None, preload=True)
                data = epochs.get_data(units="uV")[:, :, -800:]
                for i, (sample, ev) in enumerate(zip(data, epochs.events[:, 2])):
                    if ev != 1:  # 1 = rest
                        xs.append(sample.astype(np.float32))
                        ys.append(int(ev - 2 if task in ("04", "08", "12") else ev))
                        keys.append(f"{subj}R{task}-{i}")
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, X=np.stack(xs), y=np.array(ys, dtype=np.int64), keys=np.array(keys))
        VOL.commit()
    z = np.load(out)
    X, y, keys = z["X"], z["y"], [str(k) for k in z["keys"]]
    # The epochs must be MAGE's epochs: same keys, same labels, and the same signal up to z-scoring.
    assert sorted(keys) == mage_keys, (len(keys), len(mage_keys), sorted(set(keys) ^ set(mage_keys))[:10])
    env = lmdb.open(MAGE_LMDB, readonly=True, lock=False)
    corr, label_mismatch = [], 0
    with env.begin() as txn:
        for j, k in enumerate(keys):
            rec = pickle.loads(txn.get(k.encode()))
            label_mismatch += int(rec["label"]) != int(y[j])
            if j % 97 == 0:
                a = np.asarray(rec["sample"], dtype=np.float64)
                b = X[j].astype(np.float64)
                b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-6)
                corr.append(float(np.mean([np.corrcoef(a[c], b[c])[0, 1] for c in range(64)])))
    env.close()
    assert label_mismatch == 0, f"{label_mismatch} labels differ from MAGE's LMDB"
    assert min(corr) > 0.99, f"signals differ from MAGE's LMDB: min channel-mean correlation {min(corr)}"
    rep["data"] = {"n": int(len(y)), "shape": list(X.shape), "subjects": len(subjects),
                   "labels": {int(c): int((y == c).sum()) for c in np.unique(y)},
                   "abs_uV_median": float(np.median(np.abs(X[::50]))),
                   "keys_equal_mage_lmdb": True, "labels_equal_mage_lmdb": True,
                   "zscored_signal_corr_with_mage_min": min(corr), "n_corr_checked": len(corr)}
    write_json(f"{RUNS}/csbrain/prepare.json", rep)
    VOL.commit()
    return rep


def _build_encoder(variant: str):
    """CSBrain encoder as models/model_for_physio.py builds it, with the FT7/FT8 conflict resolved."""
    import sys

    import torch

    sys.path.insert(0, SRC)
    from models.CSBrain import CSBrain  # noqa: PLC0415

    names = [c.strip(".").upper() for c in CHANNELS]
    weights, ft = variant.split("_")
    ft_region = {"ft0": 0, "ft2": 2}[ft]
    # Frontal 0 | Parietal 1 | Temporal 2 | Occipital 3 | Central 4, as in the upstream file
    regions = [0] * 7 + [4] * 14 + [0] * 8 + [0] * 9 + [ft_region] * 2 + [2] * 6 + [1] * 9 + [3] * 5 + [3] * 4
    topology = {
        0: ["AF7", "AF3", "AFZ", "AF4", "AF8", "FP1", "FPZ", "FP2",
            "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "FT7", "FT8",
            "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6"],
        4: ["C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6"],
        2: ["FT7", "FT8", "T7", "T8", "T9", "T10", "TP7", "TP8"],  # FT7/FT8 added for the ft2 reading
        1: ["P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8"],
        3: ["PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2", "IZ"],
    }
    assert len(regions) == 64 and regions[names.index("FT7")] == ft_region
    groups: dict = {}
    for i, r in enumerate(regions):
        groups.setdefault(r, []).append((i, names[i]))
    order = []
    for r in sorted(groups):
        order.extend(i for i, _ in sorted(groups[r], key=lambda x: topology[r].index(x[1])))
    torch.manual_seed(0)
    enc = CSBrain(in_dim=200, out_dim=200, d_model=200, dim_feedforward=800, seq_len=30, n_layer=12, nhead=8,
                  brain_regions=regions, sorted_indices=order)
    info = {"variant": variant, "ft7_ft8_region": ft_region, "sorted_indices": order,
            "n_params": sum(p.numel() for p in enc.parameters())}
    if weights == "pretrained":
        sd = {k.replace("module.", ""): v for k, v in torch.load(CSB_CKPT, map_location="cpu").items()}
        own = enc.state_dict()
        match = {k: v for k, v in sd.items() if k in own and v.size() == own[k].size()}
        own.update(match)
        enc.load_state_dict(own)
        info.update(ckpt_tensors=len(sd), encoder_tensors=len(own), loaded=len(match),
                    not_loaded=sorted(set(own) - set(match)), unused_in_ckpt=sorted(set(sd) - set(match)))
    else:
        assert weights == "random"
    enc.proj_out = torch.nn.Identity()
    info["n_params_without_proj_out"] = sum(p.numel() for p in enc.parameters())
    return enc.eval(), info


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=2 * 3600, cpu=8, memory=32768)
def features(variant: str, limit: int = 0) -> dict:
    """Frozen-encoder outputs for every epoch: (N, 64, 4, 200), stored as float16."""
    import time
    from pathlib import Path

    import numpy as np
    import torch

    assert variant in VARIANTS
    VOL.reload()
    X = np.load(Path(WORK) / "physio_uv.npz")["X"]
    if limit:
        X = X[:limit]
    enc, info = _build_encoder(variant)
    enc = enc.cuda()
    start = time.time()
    out = np.empty((len(X), 64, 4, 200), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = torch.from_numpy(X[i:i + 64]).cuda().float().view(-1, 64, 4, 200) / 100.0  # as physio_dataset.py
            out[i:i + 64] = enc(x).float().cpu().numpy().astype(np.float16)
    assert np.isfinite(out).all()
    info.update(n=int(len(X)), feature_std=float(out[::20].astype(np.float32).std()),
                wall_seconds=round(time.time() - start, 1), gpu=gpu_name(), upstream_sha=CSBRAIN_SHA)
    if not limit:
        np.save(Path(WORK) / f"feat_{variant}.npy", out)
        write_json(f"{RUNS}/csbrain/features_{variant}.json", info)
        VOL.commit()
    return info


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=6 * 3600, cpu=8, memory=32768)
def probe(variant: str, seed: int, epochs: int = 50, heads: str = ",".join(HEADS)) -> dict:
    """Heads on frozen features: four validation folds, fixed test fold, best epoch by validation kappa."""
    import time
    from pathlib import Path

    import numpy as np
    import torch
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
    from torch import nn

    assert variant in VARIANTS
    VOL.reload()
    z = np.load(Path(WORK) / "physio_uv.npz")
    y_all = torch.from_numpy(z["y"]).cuda()
    subj = np.array([str(k).split("R", 1)[0] for k in z["keys"]])
    feats = torch.from_numpy(np.load(Path(WORK) / f"feat_{variant}.npy")).cuda()  # float16 on the GPU
    start = time.time()

    def make_head(kind: str, dropout: float) -> nn.Module:
        if kind == "mlp":  # models/model_for_physio.py
            return nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 200, 800), nn.ELU(), nn.Dropout(dropout),
                                 nn.Linear(800, 200), nn.ELU(), nn.Dropout(dropout), nn.Linear(200, 4))

        class Linear(nn.Module):
            def __init__(self):
                super().__init__()
                self.drop, self.fc = nn.Dropout(dropout), nn.Linear(64 * 200, 4)

            def forward(self, x):
                return self.fc(self.drop(x.mean(2).flatten(1)))  # mean over the four 1 s patches
        return Linear()

    def evaluate(head, idx, get):
        head.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(idx), 512):
                preds.append(head(get(idx[i:i + 512])).argmax(1))
        p, t = torch.cat(preds).cpu().numpy(), y_all[idx].cpu().numpy()
        return float(balanced_accuracy_score(t, p)), float(cohen_kappa_score(t, p))

    rows = []
    for cv in range(4):
        split = _split(seed, cv)
        idx = {k: torch.from_numpy(np.flatnonzero(np.isin(subj, v))).cuda() for k, v in split.items()}
        assert not (set(split["test"]) & set(split["train"])) and not (set(split["val"]) & set(split["train"]))
        tr = feats[idx["train"]].float()
        mu, sd = tr.mean(0, keepdim=True), tr.std(0, keepdim=True) + 1e-6
        del tr
        for name in heads.split(","):
            kind, lr, wd, dropout, standardise = HEADS[name]
            get = (lambda b: (feats[b].float() - mu) / sd) if standardise else (lambda b: feats[b].float())
            torch.manual_seed(seed * 10 + cv)
            head = make_head(kind, dropout).cuda()
            opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
            n_tr = len(idx["train"])
            steps = epochs * ((n_tr + 63) // 64)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)
            loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
            best = {"val_kappa": -2.0}
            for ep in range(1, epochs + 1):
                head.train()
                perm = idx["train"][torch.randperm(n_tr, device="cuda")]
                for i in range(0, n_tr, 64):
                    b = perm[i:i + 64]
                    opt.zero_grad()
                    loss = loss_fn(head(get(b)), y_all[b])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                    opt.step()
                    sched.step()
                vb, vk = evaluate(head, idx["val"], get)
                if vk > best["val_kappa"]:
                    tb, tk = evaluate(head, idx["test"], get)
                    best = {"epoch": ep, "val_bacc": vb, "val_kappa": vk, "test_bacc": tb, "test_kappa": tk}
            rows.append({"head": name, "cv_fold": cv, **best, "last_train_loss": float(loss),
                         "n_train": n_tr, "n_val": len(idx["val"]), "n_test": len(idx["test"]),
                         "test_subjects": split["test"]})
            print(variant, seed, cv, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
    tag = variant if epochs == 50 else f"smoke-{variant}"
    metrics = {"paper": "mage", "model": "csbrain", "arm": variant, "tag": tag, "seed": seed, "epochs": epochs,
               "heads": {k: dict(zip(("kind", "lr", "weight_decay", "dropout", "standardise_inputs"), v)) for k, v in HEADS.items()},
               "protocol": "MAGE folds (test fold 4, validation folds 0-3), best epoch by validation kappa; "
                           "frozen encoder in eval mode; our reconstruction, not the paper's baseline code",
               "upstream_sha": CSBRAIN_SHA, "mage_sha_for_folds": MAGE_SHA, "gpu": gpu_name(),
               "wall_seconds": round(time.time() - start, 1), "started_unix": int(start), "rows": rows}
    write_json(f"{RUNS}/csbrain/{tag}/seed{seed}/metrics.json", metrics)
    VOL.commit()
    return metrics


def _show(results):
    import statistics as st

    for m in results:
        if isinstance(m, Exception):
            print("FAILED:", repr(m)[:300])
            continue
        for h in sorted({r["head"] for r in m["rows"]}):
            r = [x for x in m["rows"] if x["head"] == h]
            print(m["tag"], m["seed"], h, f"bacc {100 * st.mean(x['test_bacc'] for x in r):.2f}",
                  f"kappa {100 * st.mean(x['test_kappa'] for x in r):.2f}", f"{m['wall_seconds']}s")


@app.local_entrypoint()
def prep():
    import json

    print(json.dumps(prepare.remote(), indent=1))


@app.local_entrypoint()
def feats(variants: str = ",".join(VARIANTS), limit: int = 0):
    import json

    for info in features.starmap([(v, limit) for v in variants.split(",")]):
        print(json.dumps({k: v for k, v in info.items() if k != "sorted_indices"}, indent=1)[:1500])


@app.local_entrypoint()
def smoke():
    _show(probe.starmap([("pretrained_ft0", 100, 2)], return_exceptions=True))


@app.local_entrypoint()
def core(seeds: str = "100,101,102", variants: str = ",".join(VARIANTS)):
    _show(probe.starmap([(v, int(s)) for v in variants.split(",") for s in seeds.split(",")],
                        return_exceptions=True))


@app.function(gpu=GPU, volumes={MNT: VOL}, timeout=6 * 3600, cpu=8, memory=32768)
def finetune(seed: int, epochs: int = 50, variant: str = "pretrained_ft0", cvs: str = "0,1,2,3") -> dict:
    """Sanity anchor: FULL fine-tuning of CSBrain with its released PhysioNet settings, on MAGE's folds.

    Not part of the claim (which is about frozen encoders). It checks that our data, checkpoint
    loading and encoder construction can reach the level CSBrain reports when fine-tuned.
    Settings from sh/finetune_CSBrain_PhysioNet.sh: lr 5e-5, weight decay 0.01, dropout 0.3,
    batch 64, label smoothing 0.1, gradient clip 1, cosine schedule; best epoch by validation kappa.
    """
    import time
    from pathlib import Path

    import numpy as np
    import torch
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
    from torch import nn

    VOL.reload()
    z = np.load(Path(WORK) / "physio_uv.npz")
    X = torch.from_numpy(z["X"]).cuda()
    y_all = torch.from_numpy(z["y"]).cuda()
    subj = np.array([str(k).split("R", 1)[0] for k in z["keys"]])
    start = time.time()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.info = _build_encoder(variant)
            self.classifier = nn.Sequential(nn.Linear(64 * 4 * 200, 800), nn.ELU(), nn.Dropout(0.3),
                                            nn.Linear(800, 200), nn.ELU(), nn.Dropout(0.3), nn.Linear(200, 4))

        def forward(self, x):
            return self.classifier(self.backbone(x.view(-1, 64, 4, 200) / 100.0).flatten(1))

    def evaluate(net, idx):
        net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                preds.append(net(X[idx[i:i + 256]]).argmax(1))
        p, t = torch.cat(preds).cpu().numpy(), y_all[idx].cpu().numpy()
        return float(balanced_accuracy_score(t, p)), float(cohen_kappa_score(t, p))

    rows = []
    for cv in [int(c) for c in cvs.split(",")]:
        split = _split(seed, cv)
        idx = {k: torch.from_numpy(np.flatnonzero(np.isin(subj, v))).cuda() for k, v in split.items()}
        torch.manual_seed(seed * 10 + cv)
        net = Net().cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0.01)
        n_tr = len(idx["train"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((n_tr + 63) // 64), eta_min=1e-6)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        best = {"val_kappa": -2.0}
        for ep in range(1, epochs + 1):
            net.train()
            perm = idx["train"][torch.randperm(n_tr, device="cuda")]
            for i in range(0, n_tr, 64):
                b = perm[i:i + 64]
                opt.zero_grad()
                loss = loss_fn(net(X[b]), y_all[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            vb, vk = evaluate(net, idx["val"])
            if vk > best["val_kappa"]:
                tb, tk = evaluate(net, idx["test"])
                best = {"epoch": ep, "val_bacc": vb, "val_kappa": vk, "test_bacc": tb, "test_kappa": tk}
        rows.append({"head": "full_finetune", "cv_fold": cv, **best, "last_train_loss": float(loss),
                     "n_train": n_tr, "test_subjects": split["test"]})
        print("finetune", variant, seed, cv, {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
    tag = f"finetune-{variant}" if epochs == 50 else f"smoke-finetune-{variant}"
    metrics = {"paper": "mage", "model": "csbrain", "arm": f"finetune-{variant}", "tag": tag, "seed": seed,
               "epochs": epochs, "protocol": "full fine-tuning, released PhysioNet settings, MAGE folds; "
               "sanity anchor, not part of the frozen-encoder claim",
               "upstream_sha": CSBRAIN_SHA, "mage_sha_for_folds": MAGE_SHA, "gpu": gpu_name(),
               "wall_seconds": round(time.time() - start, 1), "started_unix": int(start), "rows": rows}
    write_json(f"{RUNS}/csbrain/{tag}/seed{seed}/metrics.json", metrics)
    VOL.commit()
    return metrics


@app.local_entrypoint()
def anchor(seeds: str = "100,101,102", epochs: int = 50, cvs: str = "0,1,2,3"):
    _show(finetune.starmap([(int(s), epochs, "pretrained_ft0", cvs) for s in seeds.split(",")],
                           return_exceptions=True))
