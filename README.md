# RATEX

**RATEX: Single-Checkpoint Inter-Slice Residual Reconstruction Beyond the Training Sampling Grid**

This is the reviewer-oriented source release for RATEX (Rate-Generalizing Axial Residual Extrapolation). It contains the deployed inference/training code, 20 main fold checkpoints, 30 training-control checkpoints, frozen fold definitions, per-case evaluation results, and scripts that recompute the paper's statistics.

> **Release status:** this release is distributed under the MIT license (see `LICENSE`) and is hosted at https://github.com/hrhrhr-cpu/RATEX. No raw or processed patient data are included.

## What RATEX is

For an unobserved axial slice between observed endpoints \(c_0,c_1\), RATEX uses

\[
B_c=(1-\alpha)c_0+\alpha c_1,\qquad P_c=B_c+\lambda R_c,
\]

where a shared 2D U-Net predicts image and auxiliary-mask residuals. One checkpoint per domain/fold is trained jointly at index intervals **n = 2, 3, 5** and reused without fine-tuning at unseen **n = 8, 13, 25** (prostate: **n = 8**). There is no explicit sampling-rate or span input, no predicted flow field, and no transport-PDE solve in the deployed model. Legacy options in the runtime are research history; the released checkpoints use `mode=res` and `ablate=transport`.

The main network has **476,610 parameters** and a 16-channel input. Frozen inference residual strengths are lung 0.4, pancreas 1.0, spleen 1.0, and prostate 0.4.

## Fast reproduction: no data download or GPU

Tested commands, from the repository root:

```bash
# 1. Install dependencies; see "Environment" below for CUDA-specific PyTorch.
python -m pip install -r requirements.txt

# 2. Validate all 50 checkpoints and run CPU forward/base-equivalence tests.
python scripts/smoke_test.py

# 3. Recompute the main, B3D, and training-control statistics from per-case JSON.
python scripts/reproduce_statistics.py

# 4. Check package structure and file hashes (after validation/SHA256SUMS is present).
python scripts/verify_artifact.py --check-manifest
```

The statistics command writes to `results/recomputed/` and checks:

- numerical equality with the bundled authoritative JSON, excluding only serialized source-path fields;
- byte-for-byte equality of **S1 (772 rows)** and **S2 (1,152 rows)**;
- confirmation totals of **179 wins / 36 ties / 1 loss** across 216 cells;
- 28/28 significant confirmation wins for the restricted B3D diagnostic.

No model inference is performed by the statistical audit.

## Environment

The original experiments used Python 3.8.18, PyTorch 2.4.1+cu121, and an RTX 3090 24 GB GPU. Exact package pins are in `requirements.txt`; `environment.yml` is an equivalent conda route.

```bash
# Example CUDA 12.1 PyTorch installation:
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

CPU is sufficient for the smoke test and statistical recomputation. Full training and multi-case evaluation are GPU workloads. A clean-machine installation and full retraining are **not** claimed by the included local validation; see `validation/VALIDATION.md` for the exact checks performed.

## Public data and full inference

The study uses labeled training cohorts from Medical Segmentation Decathlon Task06 Lung, Task07 Pancreas, Task09 Spleen, and Task05 Prostate. Download, conversion, cache construction, and strict evaluation are documented in [`DATA.md`](DATA.md).

A minimal one-fold workflow after preparing the data is:

```bash
python scripts/prepare_cache.py --domain lung --fold 0 \
  --data-root data_public --cache-root flow_cache

python scripts/evaluate.py --domain lung --fold 0 \
  --data-root data_public --cache-root flow_cache \
  --device cuda --out results/rerun/rateC_lung_f0.json
```

The evaluation wrapper refuses missing inputs/caches, disallows cases outside the frozen test fold, and requires every expected `(case,n,method)` output to contain finite `psnr`, `ssim`, `psnr_org`, and `ssim_org`. It returns nonzero on incomplete coverage. Existing output files are not overwritten unless `--overwrite` is explicitly supplied.

To train a new model with the frozen recipe:

```bash
python scripts/train.py --domain lung --fold 0 \
  --data-root data_public --cache-root flow_cache \
  --gpu 0 --output runs/lung_fold0.pt
```

This is a new 20,000-update training run, not a claim of bitwise regeneration of the bundled historical checkpoint. Training outputs are never silently replaced.

## Repository map

| Path | Contents |
|---|---|
| `flowmodel/` | RATEX model, input construction, training, inference, cache builder, B3D source |
| `testbed/` | Data I/O, interpolation split, classical methods, PSNR/SSIM |
| `scripts/` | Portable audit, table export, strict train/evaluate/cache drivers, validation |
| `configs/domains.json` | Frozen domain recipes, checkpoint mappings, rates, lambdas |
| `splits/` | Case-exclusive five-fold definitions; each row is `fold train_csv test_csv` |
| `checkpoints/main/` | 20 main RATEX checkpoints (four domains x five folds) |
| `checkpoints/controls/` | 30 single-rate, no-alpha, and span-channel control checkpoints |
| `results/main/` | 53 per-case main/B3D result files |
| `results/low_rate*/` | Seen-rate deployment and classical-baseline results |
| `results/controls/` | 25 per-case training-control result files |
| `results/reference/` | Authoritative statistical JSON with portable provenance paths |
| `paper/tables/` | Supplementary pairwise tables S1/S2 and field definitions |
| `validation/` | Actual local validation records, B3D weight inventory, SHA-256 manifest |

## Result and protocol boundaries

- Statistical units are paired `(fold,case,n)` cells. Development folds are 0/1/3; confirmation folds are 2/4; all-fold summaries are descriptive.
- The audit uses 20,000 paired bootstrap resamples, seed 0, percentile 95% CIs, two-sided sign-tail p-values, and Holm correction within each baseline's available `rate x four metrics` family. Main comparisons require at least five paired units.
- Lung windows denote **lesions**, not whole lungs. Pancreas, spleen, and prostate windows denote organ masks. Prostate labels are binarized whole-gland labels; pancreas labels are the organ/tumor union produced by the conversion script.
- The unique confirmation loss is lung versus `shape_ot`, n=13, lesion-window SSIM. Spleen n=25 has only two confirmation cases and is descriptive only. Do not abbreviate the results as "all metrics win everywhere."
- B3D is a restricted 13.14M-parameter, rate-conditioned 3D U-Net diagnostic evaluated at `T<=96`; it is not one of the six classical primary baselines. Its large checkpoints are not bundled. `validation/b3d_checkpoint_inventory.json` records their names, sizes, and hashes; per-case B3D results and training code are included.
- I3Net has fold/rate-specific seen-rate checkpoints and informs deployment granularity only. No unseen-rate I3Net scores are invented. Its official upstream code/weights are not bundled, and I3Net is not part of the supported one-command evaluation path.
- The runtime retains historical names such as `lafo` and `GateRes`; in the audit these denote the deployed RATEX arm. They are not claims of a different final model. See `paper/tables/README.md`.
- A pre-existing coverage limitation remains in spleen B3D fold2/case000022/n=2,3,5: image and geometry units are absent, with public mesh coverage 36/39. The reason is not established; values are not imputed or replaced with linear predictions. This is outside the six-classical primary RATEX table.
