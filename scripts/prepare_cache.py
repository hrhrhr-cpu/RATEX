#!/usr/bin/env python3
"""Build all displacement caches needed by a frozen RATEX fold."""
from pathlib import Path
import argparse
import subprocess
import sys

from common import ROOT, domain_config, domain_environment, read_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=("lung", "pancreas", "spleen", "prostate"))
    ap.add_argument("--fold", type=int, required=True, choices=range(5))
    ap.add_argument("--data-root", type=Path, default=ROOT / "data_public")
    ap.add_argument("--cache-root", type=Path, default=ROOT / "flow_cache")
    ap.add_argument("--which", choices=("train", "test", "all"), default="all")
    ap.add_argument("--ns", default="", help="Default: training plus principal unseen rates for this domain")
    ap.add_argument("--ndir", type=int, default=24)
    a = ap.parse_args()
    cfg = domain_config(a.domain)
    train, test = read_fold(a.domain, a.fold)
    cases = train if a.which == "train" else test if a.which == "test" else sorted(set(train + test))
    rates = ([int(x) for x in a.ns.split(",") if x.strip()] if a.ns else
             sorted(set(cfg["train_rates"] + cfg["unseen_rates"])))
    env = domain_environment(a.domain, a.data_root, a.cache_root)
    for case in cases:
        cache = Path(env["LAFO_CACHE"]) / f"{case}_n{rates[0]}.npz"
        image = Path(env["LAFO_RAW"]) / "train" / f"{cfg['modality']}_images" / f"case{case}.nii.gz"
        label = Path(env["LAFO_RAW"]) / "train" / f"{cfg['modality']}_labels" / f"case{case}.nii.gz"
        if not image.is_file() or not label.is_file():
            raise SystemExit(f"Missing input for {case}: {image} / {label}")
        if not cache.parent.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "flowmodel/prep_flow.py"), "--split", "train",
           "--cases", ",".join(cases), "--ns", ",".join(map(str, rates)),
           "--ndir", str(a.ndir), "--out", env["LAFO_CACHE"]]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    missing = [f"{case}_n{n}.npz" for case in cases for n in rates
               if not (Path(env["LAFO_CACHE"]) / f"{case}_n{n}.npz").is_file()]
    if missing:
        raise SystemExit(f"Cache postflight failed; missing {len(missing)} files: {missing[:10]}")
    print(f"Cache coverage passed: {len(cases)} cases x {len(rates)} rates = {len(cases) * len(rates)} files")


if __name__ == "__main__":
    main()
