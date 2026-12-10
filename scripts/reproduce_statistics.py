#!/usr/bin/env python3
"""Recompute all paper statistics from bundled per-case results and check references."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

from export_s1 import export

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def without_source_paths(value):
    if isinstance(value, dict):
        return {k: without_source_paths(v) for k, v in value.items()
                if k not in {"sources", "sources_a", "sources_b"}}
    if isinstance(value, list):
        return [without_source_paths(v) for v in value]
    return value


def first_difference(a, b, path="$"):
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys differ: {set(a) ^ set(b)}"
        for key in a:
            diff = first_difference(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
    elif isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            diff = first_difference(x, y, f"{path}[{i}]")
            if diff:
                return diff
    elif a != b:
        return f"{path}: {a!r} != {b!r}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results",
                    help="Result root containing main/, low_rate/, low_rate_baselines/, controls/")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/recomputed")
    ap.add_argument("--skip-reference-check", action="store_true",
                    help="Recompute without comparing to the bundled paper references")
    a = ap.parse_args()
    results = a.results_dir.resolve()
    out = a.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"RATEX_ROOT": str(ROOT), "RATEX_RESULTS_DIR": str(results),
                "RATEX_CONTROLS_DIR": str(results / "controls"),
                "RATEX_AUDIT_OUT": str(out), "RATEX_CONTROLS_OUT": str(out)})
    for name in ("audit_ratex.py", "summarize_ratex_controls.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=ROOT,
                       env=env, check=True)
    s1_rows = export(out / "ratex_main_results.json", out / "S1_ratex_pairwise_results.csv")
    main_doc = json.loads((out / "ratex_main_results.json").read_text())
    controls_doc = json.loads((out / "ratex_controls_stats.json").read_text())
    report = {
        "status": "recomputed",
        "s1_rows": s1_rows,
        "s2_rows": sum(len(c["cells"]) for c in controls_doc["comparisons"]),
        "main_comparisons": len(main_doc["pairwise_comparisons"]),
        "control_comparisons": len(controls_doc["comparisons"]),
        "confirmation_totals": main_doc["confirmation_totals_six_classical"],
        "reference_check": "skipped" if a.skip_reference_check else "pending",
        "outputs": {},
    }
    if not a.skip_reference_check:
        checks = [
            (out / "S1_ratex_pairwise_results.csv", ROOT / "paper/tables/S1_ratex_pairwise_results.csv"),
            (out / "ratex_controls_stats.csv", ROOT / "paper/tables/S2_ratex_controls.csv"),
        ]
        for generated, reference in checks:
            if generated.read_bytes() != reference.read_bytes():
                raise SystemExit(f"Byte mismatch: {generated} != {reference}")
        for name in ("ratex_main_results.json", "ratex_controls_stats.json"):
            generated = json.loads((out / name).read_text())
            reference = json.loads((ROOT / "results/reference" / name).read_text())
            diff = first_difference(without_source_paths(generated), without_source_paths(reference))
            if diff:
                raise SystemExit(f"Numerical reference mismatch in {name}: {diff}")
        totals = main_doc["confirmation_totals_six_classical"]
        expected = {"lung": {"wins": 46, "ties": 25, "losses": 1},
                    "pancreas": {"wins": 72, "ties": 0, "losses": 0},
                    "spleen": {"wins": 37, "ties": 11, "losses": 0},
                    "prostate": {"wins": 24, "ties": 0, "losses": 0}}
        if totals != expected:
            raise SystemExit(f"Unexpected confirmation totals: {totals}")
        b3d = [c for c in main_doc["b3d_comparisons"] if c["scope"] == "confirmation"]
        if sum(c["wins"] for c in b3d) != 28 or sum(c["ties"] + c["losses"] for c in b3d) != 0:
            raise SystemExit("B3D restricted confirmation diagnostic no longer has 28/28 wins")
        report["reference_check"] = "passed_numeric_and_csv_byte_equality"
    for path in sorted(out.iterdir()):
        if path.is_file() and path.name != "statistics_validation.json":
            report["outputs"][path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    report["status"] = "passed" if not a.skip_reference_check else "recomputed_not_checked"
    (out / "statistics_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
