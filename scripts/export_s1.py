#!/usr/bin/env python3
"""Export Supplementary Table S1 from the authoritative main-results JSON."""
from pathlib import Path
import argparse
import csv
import json

FIELDS = ("domain", "scope", "comparison", "method_a", "method_b", "n", "metric",
          "n_pairs", "a_mean", "b_mean", "delta", "ci_low", "ci_high", "p_raw",
          "p_holm", "verdict")


def export(main_json, output):
    doc = json.loads(Path(main_json).read_text())
    rows = []
    for comparison in doc["pairwise_comparisons"] + doc["b3d_comparisons"]:
        for cell in comparison["cells"]:
            rows.append({
                "domain": cell["domain"], "scope": cell["scope"],
                "comparison": cell["comparison"], "method_a": cell["method_a"],
                "method_b": cell["method_b"], "n": cell["n"], "metric": cell["metric"],
                "n_pairs": cell["n_pairs"], "a_mean": cell["a_mean"],
                "b_mean": cell["b_mean"], "delta": cell["delta_mean_a_minus_b"],
                "ci_low": cell["ci95_percentile"][0], "ci_high": cell["ci95_percentile"][1],
                "p_raw": cell["p_raw"], "p_holm": cell["p_adj_holm"],
                "verdict": cell["verdict"],
            })
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-json", type=Path, default=root / "results/recomputed/ratex_main_results.json")
    ap.add_argument("--out", type=Path, default=root / "results/recomputed/S1_ratex_pairwise_results.csv")
    a = ap.parse_args()
    print(f"Wrote {export(a.main_json, a.out)} rows to {a.out}")


if __name__ == "__main__":
    main()
