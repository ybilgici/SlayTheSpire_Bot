"""Eğitim girişi (Süleyman). Örnek:
    python train.py --config configs/ppo.yaml --seed 2
Her koşu runs/<isim>_seed<k>/ altına yazar: config.yaml, meta.json (git commit, makine, süre),
TensorBoard logları, checkpoint'ler, validasyon sonuçları.
Eğitimi bir makineden diğerine yarıda TAŞIMAYIN.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import yaml

from stsbot.config import ROOT, load_config


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def make_run_dir(cfg: dict, config_path: str, seed: int) -> str:
    name = os.path.splitext(os.path.basename(config_path))[0]
    run_dir = os.path.join(ROOT, cfg["logging"]["runs_dir"], f"{name}_seed{seed}")
    os.makedirs(run_dir, exist_ok=False)          # var olan koşunun üstüne yazmaz
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    meta = {
        "seed": seed, "config": config_path, "git_commit": git_commit(),
        "machine": platform.node(), "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(), "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/ppo.yaml | ppo_asym.yaml | dqn.yaml")
    ap.add_argument("--seed", type=int, required=True, help="eğitim seed'i (0-4)")
    ap.add_argument("--dry-run", action="store_true", help="sadece koşu klasörünü oluştur")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_dir = make_run_dir(cfg, args.config, args.seed)
    print(f"koşu klasörü: {run_dir}")
    if args.dry_run:
        return
    # TODO (Süleyman): faz 1 -> faz 2 (StsAct1Env(phase=1) / StsAct1Env(phase=2), docs/SIM_ENV.md)
    #   method == "ppo": MaskablePPO (+ asymmetric_critic ise stsbot.policies)
    #   method == "dqn": stsbot.dqn
    #   validasyon: her cfg.eval.val_every_steps adımda validation_seeds() ile; en iyi checkpoint
    raise NotImplementedError("Süleyman: eğitim döngüsü")


if __name__ == "__main__":
    main()
