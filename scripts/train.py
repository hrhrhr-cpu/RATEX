#!/usr/bin/env python3
"""Train one frozen RATEX domain/fold recipe with strict input and output checks."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

from common import ROOT, case_paths, domain_config, domain_environment, read_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=("lung", "pancreas", "spleen", "prostate"))
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--data-root", type=Path, default=ROOT / "data_public")
    ap.add_argument("--cache-root", type=Path, default=ROOT / "flow_cache")
    ap.add_argument("--output", type=Path, required=True, help="New checkpoint path; existing files are never replaced")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value for single-GPU training")
    a = ap.parse_args()
    output = a.output.resolve()
    log = output.parent / f"train_{output.stem}.log"
    if output.exists() or log.exists():
        raise SystemExit(f"Refusing to overwrite training output or log: {output} / {log}")
    cfg = domain_config(a.domain)
    train, _ = read_fold(a.domain, a.fold)
    env = domain_environment(a.domain, a.data_root, a.cache_root)
    env["LAFO_TRAIN_CASES"] = ",".join(train)
    for case in train:
        image, label = case_paths(env, case)
        if not image.is_file() or not label.is_file():
            raise SystemExit(f"Missing training NIfTI: {image} / {label}")
        for n in cfg["train_rates"]:
            cache = Path(env["LAFO_CACHE"]) / f"{case}_n{n}.npz"
            if not cache.is_file():
                raise SystemExit(f"Missing training cache: {cache}; run scripts/prepare_cache.py --which train")
    output.parent.mkdir(parents=True, exist_ok=True)
    recipe = cfg["training"]
    cmd = [sys.executable, str(ROOT / "flowmodel/train.py"),
           "--iters", "20000", "--bs", "32", "--lr", "3e-4", "--base", "32", "--depth", "3",
           "--workers", "3", "--mode", "res", "--ablate", "transport", "--seed", "0",
           "--ns", ",".join(map(str, cfg["train_rates"])), "--gpu", str(a.gpu),
           "--tag", output.stem, "--out", str(output.parent),
           "--org_weight", recipe["org_weight"],
           "--lambda_org", str(recipe["lambda_org"]),
           "--lambda_ssim_org", str(recipe["lambda_ssim_org"]),
           "--lambda_org_rmse", str(recipe["lambda_org_rmse"])]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    if not output.is_file():
        raise SystemExit(f"Training returned without creating {output}")
    import torch
    sys.path.insert(0, str(ROOT / "flowmodel"))
    from fm import build_lafo
    ck = torch.load(output, map_location="cpu", weights_only=True)
    args = ck["args"]
    required = {"iters": 20000, "bs": 32, "mode": "res", "ablate": "transport",
                "seed": 0, "base": 32, "depth": 3, **recipe}
    for key, value in required.items():
        if args.get(key) != value:
            raise SystemExit(f"Checkpoint recipe mismatch {key}: {args.get(key)!r} != {value!r}")
    if ck.get("it") != 20000:
        raise SystemExit(f"Incomplete checkpoint: it={ck.get('it')}")
    if not all(torch.isfinite(t).all() for t in ck["sd"].values()):
        raise SystemExit("Non-finite tensor in trained checkpoint")
    net = build_lafo(args, "cpu")
    count = sum(p.numel() for p in net.parameters())
    if count != 476610:
        raise SystemExit(f"Unexpected parameter count: {count}")
    print(f"Training postflight passed: it=20000, params={count}, all tensors finite, output={output}")


if __name__ == "__main__":
    main()
