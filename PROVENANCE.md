# Source-release provenance

## Scope

This directory was assembled on 2026-12-10 as a new, portable reviewer release for the RATEX manuscript. It is not a wholesale copy of the research workspace. No remote repository was created or modified during packaging.

## Included source assets

- Runtime source was consolidated from the shared OAR runtime and RATEX experiment scripts.
- Deployment behavior follows : `P=B+lambda R`, `mode=res`, `ablate=transport`.
- Fold definitions are copied without changing case assignments.
- Main, seen-rate, B3D, and training-control per-case results are included without changing metric values.
- Twenty main and thirty control checkpoints are included.
- Reference statistical JSON retains the original numerical content. Only absolute source-path strings were converted to package-relative provenance paths.

## Release-only portability and safety changes

- Package-relative paths replace local research roots.
- Audit output and alternate result roots are configurable through environment variables.
- S1 export includes both six-classical and B3D comparison families.
- `final_table.py` adds an explicit device option and safe `torch.load(..., weights_only=True)` calls.
- Strict cache/training/evaluation wrappers add preflight, postflight, and no-overwrite behavior.
- MSD download uses atomic `.part` downloads, TAR validation, safe extraction, and failure exit status.
- Conversion accepts source/destination arguments and refuses accidental overwrites.
- CPU smoke, artifact hygiene, and deterministic SHA-256 manifest scripts were added.

These changes do not intentionally alter model weights, fold membership, recorded per-case metrics, or statistical estimators. Exact validation results are recorded separately in `validation/VALIDATION.md` and the JSON reports.

## Deliberately excluded

- Raw MSD TARs, processed NIfTI data, flow caches, qualitative NPZ caches.
- Logs, temporary result files, Python bytecode, local backups, migration records.
- DOCX/PDF/PPTX builds and unrelated earlier-paper materials.
- Twenty large B3D diagnostic weights; see `b3d_checkpoint_inventory.json` for hashes.
- I3Net official upstream code and its 33 fold/rate-specific checkpoints.
- Private data and remote-server content.

## License and URL

This release is distributed under the MIT license; see `LICENSE`. The public repository is https://github.com/hrhrhr-cpu/RATEX. Public MSD data are not redistributed here; their original terms continue to apply to separately downloaded datasets.
