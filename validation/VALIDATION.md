# Validation actually performed during packaging

Date: 2026-12-10. These records describe local checks on the assembled release; they are not claims that all experiments were rerun.

## Passed

### Python syntax and structure

- All release Python files compiled successfully during the packaging check.
- `scripts/verify_artifact.py` passed the required file counts, result-cell finite-metric scan, fold exclusivity, excluded-artifact scan, and machine-specific-path scan.
- Frozen cohort sizes are lung 55, pancreas 273, spleen 33, and prostate 24 (385 total).
- The result scan covers 27,634 per-case method cells in the input result directories.

### Checkpoint and CPU model tests

`checkpoint_smoke_original_environment.json`:

- Python 3.8.18, PyTorch 2.4.1+cu121, NumPy 1.24.4.
- All 20 main and 30 control checkpoints loaded with `torch.load(..., weights_only=True)`.
- Every main checkpoint passed the frozen recipe, `it=20000`, finite tensors, direct finite forward, and 476,610-parameter checks.
- Four-domain deployed CPU inference produced finite outputs.
- For all four domains, `lambda=0` matched the analytic linear interpolation base exactly on the synthetic test (`max_abs_error=0`).

`checkpoint_smoke.json` additionally passed under Python 3.10.9, PyTorch 2.1.0+cu121, and NumPy 1.26.4. This is a compatibility smoke result, not the original training environment.

### Statistical recomputation

Both the original pinned environment and the additional Python 3.10 environment passed:

- S1: 772 rows, byte-for-byte equal to `paper/tables/S1_ratex_pairwise_results.csv`.
- S2: 1,152 rows, byte-for-byte equal to `paper/tables/S2_ratex_controls.csv`.
- Main and control numerical JSON matched the authoritative reference after excluding only source-path fields.
- Confirmation totals: lung 46/25/1, pancreas 72/0/0, spleen 37/11/0, prostate 24/0/0 (wins/ties/losses).
- B3D restricted diagnostic: 28/28 significant confirmation wins.

See `statistics_original_environment.json` and `../results/recomputed/statistics_validation.json`.

### Real one-case evaluation positive control

A fresh CPU evaluation used the assembled release, bundled lung fold0 checkpoint, existing converted public MSD lung case000001, and its displacement cache at n=8. All seven supported methods completed and the strict postflight accepted seven complete cells with four finite metrics each.

Comparison with the historical same-cell results:

- All six classical methods: exact equality for all four metrics.
- RATEX: maximum absolute metric difference `3.3659903351690446e-05`, consistent with CPU/GPU floating-point differences; no claim of bitwise inference identity is made.

See `one_case_evaluation_result.json` and `one_case_evaluation_comparison.json`.

### Negative preflight control

A deliberately missing data root caused a nonzero exit with `Missing NIfTI input` before inference, and no evaluation output was created. See `preflight_negative_control.json`.

### Archive integrity

The final `validation/SHA256SUMS` is generated after the files above and this report. `scripts/verify_artifact.py --check-manifest` checks both individual hashes and complete manifest coverage. The final archive size/hash are supplied alongside the archive, not embedded circularly in this report.

## Not run during packaging

- No GitHub repository creation, external upload, commit, or push.
- No raw MSD download or full MSD reconversion.
- No full cache rebuild.
- No full multi-fold evaluation; only the one-case positive control above was newly evaluated.
- No model retraining, including no B3D or control retraining.
- No clean-machine/empty-environment installation test.
- No Microsoft Word/WPS validation of manuscript formats; DOCX/PDF/PPTX products are not included.
- No new I3Net inference; its official upstream code and weights are not bundled.

Accordingly, the package establishes reproducible statistics, checkpoint/model integrity, and a real one-case evaluation path, while leaving full data/GPU reproduction for the reviewer workflow in `DATA.md`.
