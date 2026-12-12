# Runbook

Exact commands, in order, for running this pipeline for real — both
today (synthetic) and once real data lands.

## Right now (no real data needed)

```bash
source .venv/bin/activate
pytest tests/ -v                                              # ~9s, 37 tests, all green

python -m neurovision.pipeline.train_clinical_baseline         # Model 1, synthetic
python -m neurovision.pipeline.train_retina_model --modality oct                    # Model 2/3, Bissig-shaped synthetic
python -m neurovision.pipeline.train_retina_model --modality octa --n_ad 26 --n_hc 13  # Model 2/3, ROSE-1-shaped synthetic
python -m neurovision.pipeline.train_fusion_model               # Model 4/5, synthetic integration test
python -m neurovision.pipeline.run_explainability                # Grad-CAM -> stats, synthetic
python -m neurovision.pipeline.run_stats_tests                   # DeLong/bootstrap/LRT, synthetic
```

Expect the OCT run to show AUROC very close to 1.0 — this is expected and
correct, not a leakage bug: the synthetic generator makes AD-labeled
volumes deterministically different, so the classification task is
trivially easy by construction. It proves the training loop works. It
proves nothing about real biology. The OCTA run (smaller synthetic
signal) is closer to what real-data variance will actually look like —
notice the wide 0.607 +/- 0.219 fold-to-fold spread even in a synthetic,
deliberately-separable setup; real Bissig/ROSE-1 data should be expected
to look at least this noisy, likely noisier.

## Once Bissig OCT data is downloaded (see docs/DATA_ACQUISITION.md)

```python
# In a notebook or a small script:
from neurovision.data.oct_reader import build_bissig_manifest
manifest = build_bissig_manifest()          # raises ManifestBuildError with next steps if it can't parse your folder layout
print(manifest.head())
print(manifest["group"].value_counts())     # sanity check: should be ~14/14

from neurovision.pipeline.run_leakage_audit import audit_manifest, print_audit_report
print_audit_report(audit_manifest(manifest))   # MUST show PASSED before continuing
```

Then wire the real manifest into `pipeline/train_retina_model.py` in
place of `synthetic_image_cohort(...)` — load each patient's volume via
`oct_reader.load_volume(row, image_size=IMAGE_SIZE)`, stack into the same
`(N, n_slices, H, W)` shape the synthetic function returns, and the rest
of the script (CV, training, evaluation) needs no changes.

## Once ADNI data is downloaded

```bash
python -m neurovision.pipeline.train_clinical_baseline --adnimerge /path/to/ADNIMERGE.csv
```

If this raises `AdniSchemaError`, run:

```python
import pandas as pd
raw = pd.read_csv("/path/to/ADNIMERGE.csv", low_memory=False)
print(raw.columns.tolist())
```

and update `ADNIMERGE_COLUMN_MAP` in `data/adni_loader.py` to match.

## Once ROSE-1 data is downloaded

Same pattern as Bissig, via `data/octa_reader.py`'s
`build_rose1_manifest()` / `load_octa_image()`.

## Once UK Biobank / AlzEye access is granted

Write a new loader function returning `(clinical_df, images)` in the same
shape `data.synthetic.synthetic_linked_multimodal_cohort` returns, and
swap it in at the top of `pipeline/train_fusion_model.py`'s `main()`.
Nothing in `models/fusion.py` changes.

## Before reporting ANY number in a paper, poster, or abstract

Check that the script that produced it did **not** print a line
containing "SYNTHETIC" to stderr. If it did, it is a pipeline validation
result, not a scientific finding — see the locked Statistical Analysis
Plan for what a reportable result actually requires (real data, patient-
level splits, leakage audit passed, DeLong/bootstrap significance, and
pre-specified confounder adjustment).
