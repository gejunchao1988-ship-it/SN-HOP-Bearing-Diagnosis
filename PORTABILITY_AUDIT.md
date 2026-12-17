# Portability and provenance audit

## Scope

This note describes the [fixed SN-HOP snapshot](https://github.com/gejunchao1988-ship-it/SN-HOP-Bearing-Diagnosis/tree/6ea57e77c789ae07263cae3d22af6f9c6b8b9eda). The staging language in that snapshot describes its development history. The repository is public. The authors have not issued a software license for the SN-HOP code. The data and third-party components retain their respective terms.

## Historical implementation

- The canonical implementation was reconstructed after part of the original working source was lost. [Code provenance](canonical_v1/CODE_PROVENANCE.md) records the reconstruction.
- The snapshot includes historical programs and saved CSV files. It excludes raw Paderborn measurements and large derived NumPy caches.
- Some source defaults were changed from temporary paths under `/mnt/data` to project-relative paths. The changes are listed in [the path manifest](provenance/portable_path_patches.json).
- The Python sources passed syntax checks. Task-level accuracy and F1 scores for the canonical comparisons were checked against saved predictions.
- A full independent rerun of all historical stages on a second machine remains unverified. Some scripts depend on the original directory layout, archived features or a privately retained canonical archive. Check the script-specific requirements for `SNHOP_V1_ROOT`, `SNHOP_RAW_DIR` and `SNHOP_CANONICAL_ARCHIVE`.

## Supplementary checks

The repository script `scripts/check_recorded_predictions.py` covers the five canonical representations. The supplementary archive `SNHOP_Reproducibility_v1.0.0.zip` has its own verification script, dependency list and file checksums. Its README maps the additional analyses to the manuscript tables. The [repository README](README.md) gives the archive checksum and separate instructions for each environment.
