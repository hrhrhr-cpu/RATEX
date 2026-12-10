#!/usr/bin/env python3
"""Strict RATEX evaluation: preflight inputs and require complete finite output."""
from pathlib import Path
import argparse
import json
import math
import os
import subprocess
import sys

from common import (ROOT, CLASSICAL, METRICS, case_paths, checkpoint_path,
                    domain_config, domain_environment, read_fold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=("lung", "pancreas", "spleen", "prostate"))
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--data-root", type=Path, default=ROOT / "data_public")
    ap.add_argument("--cache-root", type=Path, default=ROOT / "flow_cache")
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--rates", default="", help="Default: principal unseen rates for this domain")
    ap.add_argument("--cases", default="", help="Optional subset of the frozen fold test cases")
    ap.add_argument("--device", default=os.environ.get("RATEX_DEVICE", "cuda"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.out.exists() and not a.overwrite:
        raise SystemExit(f"Refusing to overwrite {a.out}; choose a new path or pass --overwrite")
    cfg = domain_config(a.domain)
    _, test_cases = read_fold(a.domain, a.fold)
    cases = a.cases.split(",") if a.cases else test_cases
    unknown = set(cases) - set(test_cases)
    if unknown:
        raise SystemExit(f"Cases are outside the frozen test fold: {sorted(unknown)}")
    rates = ([int(x) for x in a.rates.split(",") if x.strip()] if a.rates else cfg["unseen_rates"])
    if not rates or any(n < 2 for n in rates):
        raise SystemExit("Rates must be integers >=2")
    ckpt = a.checkpoint.resolve() if a.checkpoint else checkpoint_path(a.domain, a.fold)
    if not ckpt.is_file():
        raise SystemExit(f"Missing checkpoint: {ckpt}")
    env = domain_environment(a.domain, a.data_root, a.cache_root)
    import nibabel as nib
    expected = set()
    for case in cases:
        image, label = case_paths(env, case)
        if not image.is_file() or not label.is_file():
            raise SystemExit(f"Missing NIfTI input: {image} / {label}")
        shape = nib.load(str(image)).shape
        if len(shape) != 3:
            raise SystemExit(f"Expected a 3-D converted volume, got {shape}: {image}")
        T = shape[2]
        for n in rates:
            if len(range(0, T, n)) < 3:
                print(f"Structural skip: {case}/n={n}, T={T} has fewer than three observed slices")
                continue
            cache = Path(env["LAFO_CACHE"]) / f"{case}_n{n}.npz"
            if not cache.is_file():
                raise SystemExit(f"Missing displacement cache: {cache}; run scripts/prepare_cache.py first")
            for method in CLASSICAL + (cfg["evaluation_method"],):
                expected.add(f"{case}_{n}_{method}")
    if not expected:
        raise SystemExit("No structurally eligible case/rate cells")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    methods = ",".join(CLASSICAL + (cfg["evaluation_method"],))
    spec = f"{cfg['model_key']}={ckpt}"
    cmd = [sys.executable, str(ROOT / "scripts/final_table.py"), "--split", "train",
           "--cases", ",".join(cases), "--ns", ",".join(map(str, rates)),
           "--methods", methods, "--lafo_ckpts", spec, "--device", a.device,
           "--out", str(a.out.resolve())]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    if not a.out.is_file():
        raise SystemExit(f"Evaluation returned without creating {a.out}")
    rows = json.loads(a.out.read_text())
    actual = set(rows)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    invalid = []
    for key in sorted(expected & actual):
        for metric in METRICS:
            value = rows[key].get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                invalid.append(f"{key}:{metric}={value}")
    if missing or extra or invalid:
        raise SystemExit(f"Evaluation postflight failed: missing={missing[:20]}, extra={extra[:20]}, "
                         f"invalid={invalid[:20]} (counts {len(missing)}/{len(extra)}/{len(invalid)})")
    print(f"Evaluation coverage passed: {len(cases)} cases, {len(expected)} complete method cells, "
          f"four finite metrics per cell")


if __name__ == "__main__":
    main()
