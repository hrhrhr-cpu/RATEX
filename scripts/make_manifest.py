#!/usr/bin/env python3
"""Write a deterministic SHA-256 manifest for every release file except the manifest itself."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation/SHA256SUMS"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p != OUT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(f"{sha256(p)}  {p.relative_to(ROOT)}\n" for p in files))
    print(f"Wrote {len(files)} hashes to {OUT}")


if __name__ == "__main__":
    main()
