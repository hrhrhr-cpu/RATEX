"""Shared, portable paths and protocol helpers for the RATEX release."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("lung", "pancreas", "spleen", "prostate")
METRICS = ("psnr", "ssim", "psnr_org", "ssim_org")
CLASSICAL = ("nearest", "linear", "pchip", "flow", "shape", "shape_ot")


def configs():
    return json.loads((ROOT / "configs/domains.json").read_text())


def domain_config(domain):
    try:
        return configs()[domain]
    except KeyError:
        raise ValueError(f"Unknown domain {domain!r}; choose from {DOMAINS}") from None


def read_fold(domain, fold):
    """Return (training cases, test cases) from a frozen case-exclusive fold row."""
    cfg = domain_config(domain)
    rows = {}
    for line in (ROOT / cfg["split_file"]).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 3:
            raise ValueError(f"Malformed fold row: {line!r}")
        k = int(fields[0])
        if k in rows:
            raise ValueError(f"Duplicate fold {k} in {cfg['split_file']}")
        rows[k] = tuple([x for x in fields[j].split(",") if x] for j in (1, 2))
    if fold not in rows:
        raise ValueError(f"Fold {fold} is absent from {cfg['split_file']}")
    train, test = rows[fold]
    if not train or not test or set(train) & set(test):
        raise ValueError(f"Empty or non-exclusive fold {domain}/{fold}")
    return train, test


def checkpoint_path(domain, fold):
    return ROOT / domain_config(domain)["checkpoint_pattern"].format(fold=fold)


def domain_environment(domain, data_root, cache_root):
    """Create the environment expected by the original runtime."""
    cfg = domain_config(domain)
    env = os.environ.copy()
    env.update({
        "LAFO_W": str(ROOT),
        "LAFO_RAW": str(Path(data_root).resolve() / cfg["dataset_dir"]),
        "LAFO_CACHE": str(Path(cache_root).resolve() / cfg["dataset_dir"]),
        "LAFO_MODALITY": cfg["modality"],
    })
    return env


def case_paths(env, case, split="train"):
    raw = Path(env["LAFO_RAW"])
    modality = env["LAFO_MODALITY"]
    return tuple(raw / split / f"{modality}_{kind}" / f"case{case}.nii.gz"
                 for kind in ("images", "labels"))
