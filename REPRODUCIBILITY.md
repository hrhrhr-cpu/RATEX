# Reproducibility notes

## Reproduction levels

| Level | Inputs | What is established |
|---|---|---|
| Statistical recomputation | Bundled per-case JSON only | Main/control estimates, bootstrap CIs, Holm-adjusted p-values, S1/S2 |
| CPU model smoke test | Bundled checkpoints only | Safe loading, recipe, parameter count, finite forward, lambda-zero base equivalence |
| One-fold inference | Public MSD conversion + caches + checkpoint | Fresh image/window metrics under the original split |
| Full retraining | Public MSD conversion + caches + GPU | New training run under the frozen recipe; not bitwise historical-checkpoint regeneration |

The first two levels are validated locally in `validation/`. A clean-machine install, full data rebuild, full multi-fold GPU evaluation, and full retraining were not rerun during packaging.

## Statistical protocol

The audit code in `scripts/audit_ratex.py` preserves the original algorithms and internal result keys. Source paths were made relative and output directories were made configurable; numerical operations were not redesigned.

- Metrics: full-frame PSNR/SSIM and target-window PSNR/SSIM.
- Target windows: at least 16 GT mask pixels; bounding box expanded by two pixels on each side; skip if either side is shorter than seven pixels.
- Full-frame slices with peak-to-valley range below `1e-3` are excluded.
- Statistical unit: paired `(fold,case,n)` within each baseline and metric.
- Development folds: 0/1/3. Confirmation folds: 2/4. All folds: descriptive.
- Main unseen rates: 8/13/25, except prostate 8 only.
- Minimum main comparison size: five paired units.
- Bootstrap: 20,000 resamples, seed 0, percentile 95% CI, two-sided sign-tail p-value.
- Multiplicity: Holm within each baseline's available `rate x four metrics` family.

`scripts/reproduce_statistics.py` also exports B3D rows into S1. The six-classical primary table has 672 S1 rows; the additional 100 B3D diagnostic rows give 772 rows total.

## Checkpoint naming and deployment

| Domain | Checkpoint pattern | Audit method key | Lambda |
|---|---|---|---:|
| Lung | `ln2_lung_{fold}.pt` | `ln2@l0.4` | 0.4 |
| Pancreas | `ln_pancreas_{fold}.pt` | `ln` | 1.0 |
| Spleen | `ln2_spleen_{fold}.pt` | `ln2` | 1.0 |
| Prostate | `e43_prostate_mask_{fold}.pt` | `abl@l0.4` | 0.4 |

Every main checkpoint records `it=20000`, batch size 32, `mode=res`, `ablate=transport`, seed 0, training rates 2/3/5, width 32, depth 3, and learning rate `3e-4`. Lung/spleen organ-loss weights are zero. Pancreas uses organ L1 1.0 and organ SSIM 0.3. Prostate additionally uses organ RMSE 1.0.

Input-affecting inference flags are read from each checkpoint through `build_lafo`/`lafo_flags`; callers must not reconstruct them from memory.

## Frozen result interpretation

Confirmation results against six classical baselines:

| Domain | Wins | Ties | Losses |
|---|---:|---:|---:|
| Lung | 46 | 25 | 1 |
| Pancreas | 72 | 0 | 0 |
| Spleen | 37 | 11 | 0 |
| Prostate | 24 | 0 | 0 |
| **Total** | **179** | **36** | **1** |

The sensitivity analysis excluding lung n=25 and prostate n=8 gives 168 cells and 139/28/1. The only confirmation loss is lung versus `shape_ot`, n=13, lesion-window SSIM. Another loss occurs on a lung development cell at n=25. Spleen n=25 has two confirmation cases and is descriptive only.

## External dependencies not bundled

- Raw/processed MSD data and displacement caches: rebuild with `DATA.md`.
- Twenty B3D diagnostic checkpoints (1,051,511,900 bytes total): excluded to keep the source release small. Names, sizes, and SHA-256 hashes are recorded in `validation/b3d_checkpoint_inventory.json`. B3D per-case results and source remain, so the published B3D statistics are directly recomputable.
- I3Net official upstream implementation and 33 fold/rate-specific checkpoints: not bundled. No unseen-rate I3Net evaluation is claimed.
- Paper DOCX/PDF/PPTX builds, logs, old research backups, and private/local data: excluded.

## Known coverage limitation

Spleen B3D fold2/case000022/n=2,3,5 lacks image and geometry units; public mesh coverage is 36/39. The historical record does not establish the reason. The release does not call this a structural skip, impute values, or substitute linear predictions. It is outside the six-classical primary RATEX comparison.

## Determinism and portability

The statistical implementation is deterministic under the bundled NumPy-compatible environment. The local packaging validation reproduced the reference numeric JSON exactly and both CSVs byte-for-byte. Model training involves GPU kernels, data-loader scheduling, and hardware/library versions; no claim of cross-machine bitwise checkpoint identity is made.

Machine-specific research roots were removed from executable paths. Environment variables `RATEX_ROOT`, `RATEX_RESULTS_DIR`, `RATEX_AUDIT_OUT`, `RATEX_CONTROLS_DIR`, and `RATEX_CONTROLS_OUT` support non-destructive alternate audits. The original runtime variables `LAFO_RAW`, `LAFO_CACHE`, `LAFO_MODALITY`, and `LAFO_W` are set by the strict drivers.
