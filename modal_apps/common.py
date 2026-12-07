"""Shared Modal pieces: the Volume, pinned upstream commits, and a logged subprocess runner."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

VOL_NAME = "repro-eeg"
VOL = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
MNT = "/vol"
RAW, LMDB, CKPT, RUNS = f"{MNT}/raw", f"{MNT}/lmdb", f"{MNT}/ckpt", f"{MNT}/runs"

# Upstream code is cloned at these commits when the image is built. It is not vendored:
# neither repository states a licence.
DEFT_REPO, DEFT_SHA = "https://github.com/wythedee/DEFT", "875b95fe729c07b8b20b69c1104651863f984682"
MAGE_REPO, MAGE_SHA = "https://github.com/kietdoan/MAGE", "1dbbd533954148e4e903a07059a59a43892853c3"
CSBRAIN_REPO, CSBRAIN_SHA = "https://github.com/yuchen2199/CSBrain", "185aee55b24d0410a830df8dd08d03f675616998"

GPU = "A10G"


def clone_at(repo: str, sha: str, dest: str) -> str:
    """Shell command that clones `repo` at exactly `sha` into `dest`."""
    return (
        f"git init -q {dest} && cd {dest} && git remote add origin {repo} && "
        f"git fetch -q --depth 1 origin {sha} && git checkout -q FETCH_HEAD && "
        f"test \"$(git rev-parse HEAD)\" = {sha}"
    )


def run_logged(cmd: list[str] | str, log_path: str | Path, cwd: str | None = None,
               env: dict | None = None) -> float:
    """Run a command, tee stdout+stderr to `log_path`, raise on failure. Returns wall seconds."""
    import os

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, **(env or {})}
    start = time.time()
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"\n$ {cmd if isinstance(cmd, str) else ' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=cwd, env=full_env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            print(line, end="")
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}; see {log_path}")
    return time.time() - start


def gpu_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        return f"unknown ({exc})"


def write_json(path: str | Path, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
