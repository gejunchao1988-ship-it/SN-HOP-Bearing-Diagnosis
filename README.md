# SN-HOP

**Physics-Guided Speed-Normalized Harmonic Order Pooling for Bearing Fault Diagnosis Across Speeds and Unseen Bearing Specimens**

SN-HOP pools spectral peaks and local contrasts around the predicted harmonics of inner- and outer-race fault orders. The evaluation holds out entire bearing specimens during transfer between 900 and 1500 rpm.

## Code version and provenance

This public repository preserves the reconstructed SN-HOP implementation. The fixed code snapshot is [`6ea57e77c789ae07263cae3d22af6f9c6b8b9eda`](https://github.com/gejunchao1988-ship-it/SN-HOP-Bearing-Diagnosis/tree/6ea57e77c789ae07263cae3d22af6f9c6b8b9eda). Its README records the preliminary staging status at the time of that commit.

The original working code was only partially preserved. The canonical implementation was reconstructed and checked against retained outputs. See [code provenance](canonical_v1/CODE_PROVENANCE.md) and the [portability audit](PORTABILITY_AUDIT.md).

## Software licensing

The authors have not issued a software license for the SN-HOP code. Third-party components retain their own licenses. The Paderborn dataset license applies to the data only.

## Verification of reported results

| Manuscript tables | Verification basis |
| --- | --- |
| I–III | Bearing geometry, recording manifests and experimental design. |
| IV and VI–XIII | Classification results were checked against archived recording-level predictions. |
| V | Paired statistics were recalculated from the verified task-level scores. |

These checks concern the reported classification results and paired statistics. They do not establish that every training run has been repeated independently.

### Files in the fixed snapshot

- `canonical_v1/src/` contains the reconstructed preprocessing, training, evaluation and plotting scripts.
- `canonical_v1/results/` contains task summaries, selection records and predictions. The data inventories are in `canonical_v1/evidence/`.
- `reviewer_experiments/` contains five earlier stages of supplementary experiments. File origins and path changes are recorded in `provenance/`.

To check the five canonical representations from the committed CSV files, run the following commands in the repository root using the historical Python 3.13 environment.

```bash
python -m pip install -r requirements.txt
python scripts/check_recorded_predictions.py
```

This command covers the canonical predictions only. For a canonical rerun, obtain and verify the 15 raw ZIP files listed in `canonical_v1/evidence/SNHOP_raw_archive_checksums.csv`. From `canonical_v1/`, run `python src/run_all.py --raw /path/to/archives`. Some staged scripts also require derived features and adjustments to local paths.

### Supplementary analysis archive

The separate archive `SNHOP_Reproducibility_v1.0.0.zip` contains additional controls, speed perturbation analyses, timing records and a table-by-table verification guide. It is separate from the fixed code snapshot. If downloading from [GitHub Releases](https://github.com/gejunchao1988-ship-it/SN-HOP-Bearing-Diagnosis/releases), select the named attachment. GitHub's automatic source archives contain only tracked files.

SHA-256 of the supplementary analysis archive

    7901606b231d6dcfd02d174b56f62942f7fe8773fa1a0f1556d4a645c6e5ca6b

After extracting the supplementary archive, enter its top-level directory and use a fresh Python 3.12 environment.

```bash
python -m pip install -r requirements.txt
python verify.py
```

This command verifies the inventory, checks stored predictions and comparisons, and refits the matched linear classifiers from precomputed features. See the archive README for the raw-data workflow and the limits of the BDC comparison. The archive includes the [BDC](https://github.com/GuoweiaaZhang/BDC) license notice in `source/bdc/UPSTREAM_LICENSE.txt`.

## Study scope

The benchmark includes 15 physical bearings, 600 standard-load recordings and 600 additional recordings at two other loads. The 20 transfer tasks share bearings. The load extension uses the same specimens. The matched linear comparison holds the feature count and classifier fixed to isolate the pooling centers. The nested searches compare complete pipelines. PFN-core implements the normalization stage of the published approach. GroupDRO uses a linear classifier. The BDC comparison uses a reduced training budget.

## Data attribution

The source measurements are from Christian Lessmeier et al., [KAt-DataCenter](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter), Chair of Design and Drive Technology, Paderborn University, Germany. The provider distributes the data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cite the data source and observe its noncommercial terms. The processed features are derived from those signals by windowing, filtering, spectral transforms and aggregation. The source recordings are excluded. The data provider has not endorsed this package.

C. Lessmeier, J. K. Kimotho, D. Zimmer and W. Sextro, “Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification,” PHM Society European Conference, 2016. [DOI](https://doi.org/10.36001/phme.2016.v3i1.1577)
