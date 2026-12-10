#!/usr/bin/env python3
"""Structural, hygiene, result-finiteness, and SHA-256 checks for this release."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {"results/main": 53, "results/low_rate": 15, "results/low_rate_baselines": 15,
            "results/controls": 25, "checkpoints/main": 20, "checkpoints/controls": 30}
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".json", ".yml", ".yaml", ".cff", ".gitignore"}
FORBIDDEN_SUFFIXES = {".nii", ".gz", ".npz", ".npy", ".log", ".tmp", ".pyc"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-manifest", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    errors = []
    report = {"status": "running", "counts": {}, "result_cells": 0}
    for rel, expected in EXPECTED.items():
        pattern = "*.pt" if rel.startswith("checkpoints") else "*.json"
        count = len(list((ROOT / rel).glob(pattern)))
        report["counts"][rel] = count
        if count != expected:
            errors.append(f"{rel}: {count} files, expected {expected}")
    files = sorted(p for p in ROOT.rglob("*") if p.is_file())
    if any(p.is_symlink() for p in ROOT.rglob("*")):
        errors.append("Symbolic links are not allowed in the portable archive")
    for path in files:
        rel = path.relative_to(ROOT)
        if "__pycache__" in rel.parts or ".git" in rel.parts or ".tmp." in path.name:
            errors.append(f"Temporary/repository artifact: {rel}")
        if path.suffix in FORBIDDEN_SUFFIXES and path.name != "SHA256SUMS":
            errors.append(f"Excluded data/cache/log artifact: {rel}")
        if path.suffix in TEXT_SUFFIXES or path.name == ".gitignore":
            text = path.read_text(errors="replace")
            for marker in ("/" + "home" + "/", "/" + "data" + "/", "/" + "scratch" + "/", "anaconda3" + "/envs"):
                if marker in text:
                    errors.append(f"Machine-specific path {marker} in {rel}")
    cell_pattern = re.compile(r"^\d{6}_\d+_.+")
    for folder in ("main", "low_rate", "low_rate_baselines", "controls"):
        for path in (ROOT / "results" / folder).glob("*.json"):
            doc = json.loads(path.read_text())
            for key, row in doc.items():
                if not cell_pattern.match(key):
                    continue
                report["result_cells"] += 1
                for metric in ("psnr", "ssim", "psnr_org", "ssim_org"):
                    value = row.get(metric) if isinstance(row, dict) else None
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        errors.append(f"Invalid metric: {path.relative_to(ROOT)}:{key}:{metric}")
    for domain in ("lung", "pancreas", "spleen", "prostate"):
        seen_test = set()
        for line in (ROOT / f"splits/{domain}.txt").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            train, test = set(fields[1].split(",")), set(fields[2].split(","))
            if train & test or seen_test & test:
                errors.append(f"Non-exclusive split in {domain}: {line}")
            seen_test |= test
        report.setdefault("test_cases", {})[domain] = len(seen_test)
    if report["test_cases"] != {"lung": 55, "pancreas": 273, "spleen": 33, "prostate": 24}:
        errors.append(f"Unexpected enrolled cohort sizes: {report['test_cases']}")
    manifest = ROOT / "validation/SHA256SUMS"
    if a.check_manifest:
        if not manifest.is_file():
            errors.append("Missing validation/SHA256SUMS")
        else:
            checked = 0
            for line in manifest.read_text().splitlines():
                digest, rel = line.split("  ", 1)
                path = ROOT / rel
                if not path.is_file() or sha256(path) != digest:
                    errors.append(f"Manifest mismatch: {rel}")
                checked += 1
            current = {str(p.relative_to(ROOT)) for p in files if p != manifest}
            listed = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
            if current != listed:
                errors.append(f"Manifest coverage mismatch: unlisted={sorted(current-listed)}, stale={sorted(listed-current)}")
            report["manifest_files_checked"] = checked
    report["file_count"] = len(files)
    report["total_bytes"] = sum(p.stat().st_size for p in files)
    report["errors"] = errors
    report["status"] = "passed" if not errors else "failed"
    text = json.dumps(report, indent=2) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    print(text)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
