# Data preparation

RATEX uses public **Medical Segmentation Decathlon (MSD)** data. Patient data, raw TARs, processed NIfTI volumes, and approximately 8 GB of displacement caches are deliberately excluded from the source release.

## 1. Download and extract

From the repository root:

```bash
python scripts/download_msd.py --extract
```

This downloads these public AWS archives into `data_public/raw/`:

- `Task06_Lung.tar`
- `Task07_Pancreas.tar`
- `Task09_Spleen.tar`
- `Task05_Prostate.tar`

To select one task, append its name, for example `python scripts/download_msd.py Task06_Lung --extract`. Downloads use a `.part` file followed by an atomic rename. Existing TARs are validated rather than silently trusted. Extraction rejects absolute paths, traversal, and links. Any failure produces a nonzero exit status.

The raw archives are large; ensure sufficient disk space and network access before starting. The script does not contact any private data service.

## 2. Convert to the runtime layout

```bash
python scripts/conv_msd.py --ds msd_lung
python scripts/conv_msd.py --ds msd_pancreas
python scripts/conv_msd.py --ds msd_spleen
python scripts/conv_msd.py --ds msd_prostate
```

The output layout is:

```text
data_public/msd_<domain>/
  train/{ct,mr}_images/caseXXXXXX.nii.gz
  train/{ct,mr}_labels/caseXXXXXX.nii.gz
  val/{ct,mr}_images/caseXXXXXX.nii.gz
  val/{ct,mr}_labels/caseXXXXXX.nii.gz
```

Conversion preserves the original behavior:

1. Read only the labeled `imagesTr`/`labelsTr` cohort.
2. For 4-D prostate images, select channel 0 (T2W); binarize all positive labels to whole-gland masks.
3. Binarize labels and crop all three axes around the mask with margin 0.4.
4. Scale each cropped image volume independently to uint8 using its cropped min/max.
5. Update the affine for the crop and preserve voxel spacing in the NIfTI header.
6. Put the final eight lexicographically sorted cases in `val`; all remaining labeled cases are in `train`.

**The paper's 385 enrolled cases and frozen five folds come from the converted `train` split, not the `val` split.** Lung masks are lesions; pancreas masks are the organ/tumor union; spleen masks are organs; prostate masks are binarized whole glands.

Converted files are not overwritten by default. `--overwrite` must be explicitly supplied to replace them. Use `--src` and `--dst` for non-default locations.

## 3. Build displacement caches

The deployed RATEX model has `ablate=transport` and does not use a transport prediction. Nevertheless, the unified evaluator loads a displacement-cache array before method dispatch. These files are therefore required even for the final transport-ablated model and for classical-only runs through the same evaluator.

For one fold, including every case/rate needed for training and principal unseen-rate evaluation:

```bash
python scripts/prepare_cache.py --domain lung --fold 0 \
  --data-root data_public --cache-root flow_cache
```

Use `--which train`, `--which test`, or `--which all` (default). Defaults are n=2,3,5,8,13,25; prostate defaults to n=2,3,5,8. Override with `--ns 2,3,5` when only training caches are needed. Cache generation is CPU work and can be time-consuming.

The wrapper preflights NIfTI inputs and postflights every expected `{case}_n{n}.npz` file. Existing cache files are reused by the original cache builder; use a new cache root if a clean rebuild is required.

## 4. Evaluate or train

Evaluate the six classical methods and the bundled RATEX checkpoint:

```bash
python scripts/evaluate.py --domain pancreas --fold 2 \
  --data-root data_public --cache-root flow_cache \
  --device cuda --out results/rerun/rateC_pancreas_f2.json
```

Use `--rates 2,3,5` for seen-rate evaluation or `--cases 000001,000009` for a subset of the frozen test fold. A CPU run is supported with `--device cpu`, but full multi-case evaluation may be slow.

Train a new checkpoint with the frozen domain/fold recipe:

```bash
python scripts/train.py --domain pancreas --fold 0 \
  --data-root data_public --cache-root flow_cache \
  --gpu 0 --output runs/pancreas_fold0.pt
```

The training wrapper sets the fold's training cases explicitly, requires n=2,3,5 caches, and validates the saved step count, recipe, parameter count, and finite tensors. It does not overwrite an existing checkpoint or log.

## 5. Recompute statistics from a new result tree

The default statistical command reads bundled results. To audit new results instead, arrange a separate result root with these subdirectories:

```text
<result-root>/
  main/                 # high-rate RATEX + six classical results
  low_rate/             # seen-rate RATEX results for lung/pancreas/spleen
  low_rate_baselines/   # seen-rate classical results for those domains
  controls/             # training-control results, if available
```

For a development fold, `main/rate_<domain>_f<fold>.json` may contain all unseen rates; the legacy `rate46_*`/`rateX_*` supplements are optional if their cells are already present. Confirmation files use `main/rateC_<domain>_f<fold>.json`. Keep original method keys from the evaluator. Then run:

```bash
python scripts/reproduce_statistics.py --results-dir <result-root> \
  --output-dir <new-audit-dir> --skip-reference-check
```

`--skip-reference-check` is necessary for a genuinely new experiment: it avoids demanding equality with the paper's historical outputs. Never use it to dismiss an unexpected mismatch when reproducing the bundled results.
