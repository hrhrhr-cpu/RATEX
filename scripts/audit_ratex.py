#!/usr/bin/env python3
"""Independent paper-3 audit from per-case JSON.

Main inference: LAFO is trained on n={2,3,5} and evaluated without retraining at
unseen rates n={8,13,25}. Comparisons use paired (fold,case,n) cells, 20,000 paired
bootstrap resamples, seed 0, percentile 95% CI, and Holm over available n x 4 metrics.
The margin sweep uses a common paired cohort at every n; it never subtracts means from
different case sets.
"""
from pathlib import Path
import json
import math
import os

import numpy as np

ROOT = Path(os.environ.get("RATEX_ROOT", Path(__file__).resolve().parents[1])).resolve()
RESULTS = Path(os.environ.get("RATEX_RESULTS_DIR", ROOT / "results")).resolve()
MAIN = RESULTS / "main"
LOW = RESULTS / "low_rate"
LOW_BASE = RESULTS / "low_rate_baselines"
OUT = Path(os.environ.get("RATEX_AUDIT_OUT", RESULTS / "recomputed")).resolve()


def source_path(fp):
    """Keep provenance portable when results are inside the release tree."""
    fp = Path(fp).resolve()
    try:
        return str(fp.relative_to(ROOT))
    except ValueError:
        return str(fp)
METRICS = ("psnr", "ssim", "psnr_org", "ssim_org")
DOMAINS = ("lung", "pancreas", "spleen", "prostate")
CLASS6 = ("nearest", "linear", "pchip", "flow", "shape", "shape_ot")
HIGH = (8, 13, 25)
DEV = (0, 1, 3)
CONF = (2, 4)
ALL = (0, 1, 2, 3, 4)
SCOPES = {"development": DEV, "confirmation": CONF, "all_folds": ALL}
ARM = {
    "lung": dict(low="ln2l04", high="ln2@l0.4", lowfile="ln2l04"),
    "pancreas": dict(low="ln", high="ln", lowfile="ln"),
    "spleen": dict(low="ln2", high="ln2", lowfile="ln2"),
    "prostate": dict(low=None, high="abl@l0.4", lowfile=None),
}
BASELOW = {
    "lung": LOW_BASE / "e34_lung_interp_{}.json",
    "pancreas": LOW_BASE / "e34_pancreas_interp_{}.json",
    "spleen": LOW_BASE / "e43_b3d_spleen_interp_f{}.json",
}


def read_json(fp):
    with open(fp) as f:
        return json.load(f)


def cells(fp, arm=None):
    if not Path(fp).exists():
        return {}
    out = {}
    for key, row in read_json(fp).items():
        parts = key.split("_", 2)
        if len(parts) < 3:
            continue
        case, n, method = parts[0], int(parts[1]), parts[2]
        if arm is not None and method == arm:
            method = "lafo"
        vals = {}
        for metric in METRICS:
            if metric not in row or not isinstance(row[metric], (int, float)) \
                    or not math.isfinite(row[metric]):
                raise ValueError(f"missing {metric}: {fp} {key}")
            vals[metric] = float(row[metric])
        out[(case, n, method)] = vals
    return out


def high_files(domain, fold):
    if fold in DEV:
        files = [MAIN / f"rate_{domain}_f{fold}.json"]
        if domain == "pancreas":
            files.append(MAIN / f"rateX_{domain}_f{fold}.json")
        elif domain in ("lung", "spleen", "prostate"):
            files.append(MAIN / f"rate46_{domain}_f{fold}.json")
    else:
        files = [MAIN / f"rateC_{domain}_f{fold}.json"]
    return [p for p in files if p.exists()]


def gather_high(domain, folds, only_high=True):
    out, sources = {}, []
    for fold in folds:
        for fp in high_files(domain, fold):
            sources.append(source_path(fp))
            for (case, n, method), vals in cells(fp, arm=ARM[domain]["high"]).items():
                if only_high and n not in HIGH:
                    continue
                key = (fold, case, n, method)
                if key in out:
                    if out[key] != vals:
                        raise ValueError(f"conflicting duplicate {key}: {fp}")
                    continue
                out[key] = vals
    return out, sorted(set(sources))


def gather_b3d(domain, folds):
    out, sources = {}, []
    for fold in folds:
        candidates = [MAIN / f"rate_b3d_{domain}_f{fold}.json",
                      MAIN / f"rateC_b3d_{domain}_f{fold}.json"]
        for fp in candidates:
            if not fp.exists():
                continue
            sources.append(source_path(fp))
            for (case, n, method), vals in cells(fp).items():
                if n not in HIGH:
                    continue
                out[(fold, case, n, "b3d_cv")] = vals
    return out, sorted(set(sources))


def low_source(domain, fold):
    out, src = {}, []
    arm = ARM[domain]["low"]
    if arm is None or domain not in BASELOW:
        return out, src
    armfp = LOW / f"arm_{ARM[domain]['lowfile']}_{domain}_f{fold}.json"
    if armfp.exists():
        src.append(source_path(armfp))
        for (case, n, method), vals in cells(armfp, arm="lafo").items():
            if n in (2, 3, 5):
                out[(fold, case, n, "lafo")] = vals
    basefp = Path(str(BASELOW[domain]).format(fold))
    if basefp.exists():
        src.append(source_path(basefp))
        for (case, n, method), vals in cells(basefp).items():
            if n in (2, 3, 5) and method in CLASS6:
                out[(fold, case, n, method)] = vals
    return out, sorted(set(src))


def means(data, keys):
    return {m: float(np.mean([data[k][m] for k in keys])) for m in METRICS}


def holm(ps):
    ps = np.asarray(ps, float)
    idx = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min((len(ps) - rank) * ps[i], 1.0))
        adj[i] = run
    return adj


def compare(a, b, domain, scope, name, ns, control_type="main_vs_classical", min_pairs=1):
    a = {(k[0], k[1], k[2]): v for k, v in a.items()}
    b = {(k[0], k[1], k[2]): v for k, v in b.items()}
    records, raw_ps = [], []
    for n in ns:
        keys = sorted((k for k in set(a) & set(b) if k[2] == n),
                      key=lambda k: (k[0], k[1]))
        if len(keys) < min_pairs:
            continue
        da = np.asarray([[a[k][m] for m in METRICS] for k in keys], float)
        db = np.asarray([[b[k][m] for m in METRICS] for k in keys], float)
        delta = da - db
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(keys), (20000, len(keys)))
        boot = delta[idx, :].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        ps = np.minimum(2 * np.minimum((boot <= 0).mean(0), (boot >= 0).mean(0)), 1.0)
        am, bm, md = da.mean(0), db.mean(0), delta.mean(0)
        for j, metric in enumerate(METRICS):
            rec = {
                "domain": domain, "scope": scope, "comparison": name,
                "method_a": "lafo", "method_b": control_type, "n": n,
                "metric": metric, "n_pairs": len(keys),
                "fold_case_keys": [f"f{k[0]}:{k[1]}" for k in keys],
                "a_mean": float(am[j]), "b_mean": float(bm[j]),
                "delta_mean_a_minus_b": float(md[j]),
                "ci95_percentile": [float(lo[j]), float(hi[j])],
                "p_raw": float(ps[j]),
            }
            records.append(rec); raw_ps.append(float(ps[j]))
    if not records:
        return None
    adj = holm(raw_ps)
    wins = ties = losses = 0
    for rec, pa in zip(records, adj):
        rec["p_adj_holm"] = float(pa)
        rec["verdict"] = ("win" if pa < .05 and rec["delta_mean_a_minus_b"] > 0
                          else "loss" if pa < .05 and rec["delta_mean_a_minus_b"] < 0
                          else "tie")
        wins += rec["verdict"] == "win"
        ties += rec["verdict"] == "tie"
        losses += rec["verdict"] == "loss"
    return {
        "domain": domain, "scope": scope, "comparison": name,
        "method_a": "lafo", "method_b": control_type, "folds": list(SCOPES[scope]),
        "bootstrap": {"resamples": 20000, "seed": 0, "unit": "paired (fold,case) within n",
                      "ci": "percentile 95%", "p": "two-sided sign-tail",
                      "multiplicity": f"Holm over {len(ns)} n x 4 metrics"},
        "wins": wins, "ties": ties, "losses": losses, "cells": records,
    }


def aggregate(domain, scope, folds):
    arm, sa = gather_high(domain, folds)
    data = {"lafo": {k: v for k, v in arm.items() if k[3] == "lafo"}}
    sources = {"lafo": sa}
    for method in CLASS6:
        data[method] = {k: v for k, v in arm.items() if k[3] == method}
        sources[method] = sa
    # Projection (fold, case, n) is shared across methods; method stays in the key
    # of each per-method store, so intersect projections rather than raw keys.
    projections = {m: {(k[0], k[1], k[2]): k for k in d} for m, d in data.items()}
    rows = []
    for n in [nn for nn in HIGH if any(k[2] == nn for k in arm)]:
        common = None
        for method in ["lafo"] + list(CLASS6):
            keys = {p for p in projections[method] if p[2] == n}
            common = keys if common is None else common & keys
        common = sorted(common or set(), key=lambda k: (k[0], k[1]))
        if not common:
            continue
        for method in ["lafo"] + list(CLASS6):
            vals = {m: float(np.mean([data[method][projections[method][p]][m]
                                      for p in common])) for m in METRICS}
            rows.append({
                "domain": domain, "scope": scope, "folds": list(folds), "n": n,
                "method": "GateRes" if method == "lafo" else method,
                "n_cases": len({p[1] for p in common}), "n_cells": len(common),
                "panel_role": "common cohort across deployment and six classical baselines",
                **vals, "sources": sources[method],
            })
    return rows, data, sources


def build_main():
    rows, comps = [], []
    for domain in DOMAINS:
        ns = [x for x in HIGH if x in ({k[2] for k in gather_high(domain, ALL)[0]})]
        for scope, folds in SCOPES.items():
            r, data, s = aggregate(domain, scope, folds)
            rows.extend(r)
            for method in CLASS6:
                c = compare(data["lafo"], data[method], domain, scope,
                            f"GateRes_vs_{method}", ns, min_pairs=5)
                if c:
                    c["method_b"] = method
                    for record in c["cells"]:
                        record["method_b"] = method
                    comps.append(c)
    return rows, comps


def build_b3d():
    out = []
    for domain in DOMAINS:
        for scope, folds in SCOPES.items():
            a, sa = gather_high(domain, folds)
            a = {k: v for k, v in a.items() if k[3] == "lafo"}
            b, sb = gather_b3d(domain, folds)
            ak = {(k[0], k[1], k[2]) for k in a}
            bk = {(k[0], k[1], k[2]) for k in b}
            ns = sorted({k[2] for k in ak & bk})
            if not ns:
                continue
            c = compare(a, b, domain, scope, "GateRes_vs_b3d", ns,
                        control_type="b3d rate-agnostic 3D U-Net", min_pairs=5)
            if c:
                c["method_b"] = "b3d_cv"
                for record in c["cells"]:
                    record["method_b"] = "b3d_cv"
                c["sources_a"], c["sources_b"] = sa, sb
                out.append(c)
    return out


def build_margin(fold_set=None):
    curves = {}
    for domain in DOMAINS:
        data, sources = {}, []
        if domain in BASELOW:
            for fold in ALL:
                x, s = low_source(domain, fold)
                data.update(x); sources += s
        for fold in ALL:
            for fp in high_files(domain, fold):
                sources.append(source_path(fp))
                for (case, n, method), vals in cells(fp, arm=ARM[domain]["high"]).items():
                    key = (fold, case, n, method)
                    if key in data and data[key] != vals:
                        raise ValueError(f"conflicting margin duplicate {key}")
                    data[key] = vals
        if fold_set is not None:
            data = {k: v for k, v in data.items() if k[0] in fold_set}
        projection = {m: {(k[0], k[1], k[2]): k for k in data if k[3] == m}
                      for m in ["lafo"] + list(CLASS6)}
        table = {}
        for n in sorted({k[2] for k in data}):
            common = None
            for method in ["lafo"] + list(CLASS6):
                keys = {p for p in projection[method] if p[2] == n}
                common = keys if common is None else common & keys
            common = sorted(common or [])
            if not common:
                continue
            base_means = {m: float(np.mean([data[projection[m][p]]["psnr_org"]
                                            for p in common])) for m in CLASS6}
            best = max(CLASS6, key=lambda m: base_means[m])
            a = [data[projection["lafo"][p]]["psnr_org"] for p in common]
            b = [data[projection[best][p]]["psnr_org"] for p in common]
            d = np.asarray(a) - np.asarray(b)
            rng = np.random.default_rng(0)
            boot = d[rng.integers(0, len(d), (20000, len(d)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            table[str(n)] = {
                "n_pairs": len(common), "best_classical": best,
                "lafo_psnr_org": float(np.mean(a)),
                "best_psnr_org": float(np.mean(b)),
                "margin_paired_mean": float(np.mean(d)),
                "margin_ci95": [float(lo), float(hi)],
            }
        curves[domain] = {"table": table, "sources": sorted(set(sources))}
    return curves


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_rows, main_comps = build_main()
    b3d = build_b3d()
    margin = build_margin()
    margin_confirmation = build_margin(CONF)
    totals = {}
    for domain in DOMAINS:
        cs = [c for c in main_comps if c["domain"] == domain and c["scope"] == "confirmation"]
        totals[domain] = {k: sum(c[k] for c in cs) for k in ("wins", "ties", "losses")}
    doc = {
        "schema": "ratex_main_results_v1",
        "sources": "per-case JSON; no model inference in audit",
        "rates": {"train": [2, 3, 5], "unseen": [8, 13, 25],
                  "prostate_available": [8]},
        "scope_rule": "development 0/1/3; confirmation 2/4; all folds descriptive",
        "aggregate_rows": main_rows,
        "pairwise_comparisons": main_comps,
        "confirmation_totals_six_classical": totals,
        "b3d_comparisons": b3d,
        "margin_curves": margin,
        "margin_curves_confirmation": margin_confirmation,
    }
    (OUT / "ratex_main_results.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
    print(f"Wrote {len(main_rows)} aggregate rows, {len(main_comps)} classic comparisons, "
          f"{len(b3d)} B3D comparisons, {len(margin)} margin curves")
    for domain, t in totals.items():
        print(domain, t)


if __name__ == "__main__":
    main()
