#!/usr/bin/env python3
"""Paired readout for RATEX training controls, using the paper's audit primitives.

Seen and unseen rates are separate, prespecified multiplicity families. Partial folds
are labelled as pilots and are never presented as development/confirmation results.
"""
from pathlib import Path
import csv
import json
import os
import sys

ROOT = Path(os.environ.get('RATEX_ROOT', Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_ratex as audit  # noqa: E402

RES = Path(os.environ.get('RATEX_CONTROLS_DIR', ROOT / 'results/controls')).resolve()
OUT = Path(os.environ.get('RATEX_CONTROLS_OUT', ROOT / 'results/recomputed')).resolve()
ALL = (0, 1, 2, 3, 4)
SCOPES = {'development': (0, 1, 3), 'confirmation': (2, 4), 'all_folds': ALL}
REGIMES = {'seen': (2, 3, 5), 'unseen': (8, 13, 25)}
LAM = {'lung': '@l0.4', 'pancreas': ''}
EXPERIMENTS = {
    'single_rate': ('sr2', 'sr3', 'sr5'),
    'noalpha': ('noalpha',),
    'spanchan': ('span',),
}


def gather(experiment, domain, method, folds):
    out, sources = {}, []
    suffix = LAM[domain]
    target = method + suffix
    for fold in folds:
        paths = [RES / f'{experiment}_{domain}_f{fold}.json']
        if experiment == 'spanchan' and domain == 'pancreas':
            supplemental = RES / f'spanchan_{domain}_n25_f{fold}.json'
            if supplemental.exists():
                paths.append(supplemental)
        for fp in paths:
            sources.append(audit.source_path(fp))
            for (case, n, key_method), vals in audit.cells(fp).items():
                if key_method != target:
                    continue
                key = (fold, case, n, key_method)
                if key in out:
                    raise ValueError(f'duplicate {key}: {fp}')
                out[key] = vals
    return out, sources


def main():
    comparisons = []
    for experiment, alternatives in EXPERIMENTS.items():
        for domain in ('lung', 'pancreas'):
            available = [f for f in ALL if (RES / f'{experiment}_{domain}_f{f}.json').exists()]
            if not available:
                continue
            scopes = [(f'pilot_fold_{f}', (f,)) for f in available]
            scopes += [(name, folds) for name, folds in SCOPES.items()
                       if all(f in available for f in folds)]
            for scope, folds in scopes:
                audit.SCOPES[scope] = folds
                for regime, candidates in REGIMES.items():
                    for alt in alternatives:
                        a, sa = gather(experiment, domain, 'base', folds)
                        b, sb = gather(experiment, domain, alt, folds)
                        ns = [n for n in candidates
                              if any(k[2] == n for k in a) and any(k[2] == n for k in b)]
                        if not ns:
                            continue
                        name = f'{experiment}_{regime}_base_vs_{alt}'
                        c = audit.compare(a, b, domain, scope, name, ns,
                                          control_type='recipe_matched_training_control')
                        if c is None:
                            continue
                        c['method_a'] = 'base' + LAM[domain]
                        c['method_b'] = alt + LAM[domain]
                        c['rate_regime'] = regime
                        c['sources_a'], c['sources_b'] = sa, sb
                        c['status'] = ('five_fold_descriptive' if scope == 'all_folds'
                                       else 'prespecified_scope' if scope in SCOPES
                                       else 'single_fold_pilot')
                        for rec in c['cells']:
                            rec['method_a'] = c['method_a']
                            rec['method_b'] = c['method_b']
                            rec['rate_regime'] = regime
                        comparisons.append(c)
    doc = {
        'schema': 'ratex_training_controls_v1',
        'scope_rule': 'development 0/1/3; confirmation 2/4; all folds descriptive; partial folds are pilots',
        'multiplicity_rule': 'Holm within each comparison and rate regime over available n x four metrics',
        'comparisons': comparisons,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / 'ratex_controls_stats.json'
    out.write_text(json.dumps(doc, indent=2, allow_nan=False))
    fields = ['domain', 'scope', 'comparison', 'rate_regime', 'method_a', 'method_b',
              'n', 'metric', 'n_pairs', 'fold_case_keys', 'a_mean', 'b_mean',
              'delta_mean_a_minus_b', 'ci95_percentile', 'p_raw', 'p_adj_holm', 'verdict']
    with open(OUT / 'ratex_controls_stats.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(r for c in comparisons for r in c['cells'])
    for c in comparisons:
        if not c['scope'].startswith(('all_folds', 'pilot_fold_0')):
            continue
        vals = ' '.join(f"n{r['n']}={r['delta_mean_a_minus_b']:+.4f}({r['verdict']})"
                        for r in c['cells'] if r['metric'] == 'psnr_org')
        print(f"{c['comparison']} [{c['scope']}] W/T/L={c['wins']}/{c['ties']}/{c['losses']} {vals}")
    print(f'Wrote {len(comparisons)} comparisons to {out}')


if __name__ == '__main__':
    main()
