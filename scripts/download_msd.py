#!/usr/bin/env python3
"""Download public MSD TARs atomically and optionally extract them safely."""
from pathlib import Path
import argparse
import os
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("Task05_Prostate", "Task06_Lung", "Task07_Pancreas", "Task09_Spleen")
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/{}.tar"


def validate_tar(path):
    with tarfile.open(path, "r") as tf:
        members = tf.getmembers()
        if not members:
            raise ValueError("empty archive")
    return len(members)


def safe_extract(path, output):
    """Reject absolute paths and traversal before extracting an official MSD TAR."""
    output = output.resolve()
    with tarfile.open(path, "r") as tf:
        for member in tf.getmembers():
            target = (output / member.name).resolve()
            if output not in target.parents and target != output:
                raise ValueError(f"Unsafe TAR member: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Links are not accepted in release downloader: {member.name}")
        tf.extractall(output)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*", choices=TASKS, default=list(TASKS))
    ap.add_argument("--output-dir", type=Path, default=ROOT / "data_public/raw")
    ap.add_argument("--extract", action="store_true")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for task in a.tasks:
        final = a.output_dir / f"{task}.tar"
        part = a.output_dir / f"{task}.tar.part"
        try:
            if not final.exists():
                print(f"Downloading {URL.format(task)} -> {part}", flush=True)
                urllib.request.urlretrieve(URL.format(task), part)
                os.replace(part, final)
            count = validate_tar(final)
            print(f"{task}: valid TAR, {count} members, {final.stat().st_size / 1e9:.2f} GB", flush=True)
            if a.extract:
                safe_extract(final, a.output_dir)
                print(f"{task}: extracted", flush=True)
        except Exception as exc:
            failures.append((task, f"{type(exc).__name__}: {exc}"))
            print(f"ERROR {task}: {failures[-1][1]}", flush=True)
    if failures:
        raise SystemExit(f"Download/extraction failed for {len(failures)} task(s): {failures}")


if __name__ == "__main__":
    main()
