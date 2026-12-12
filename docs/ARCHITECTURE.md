# Architecture

```
neurovision/
├── src/neurovision/
│   ├── config.py                    # every path, seed, and shared constant
│   ├── data/
│   │   ├── synthetic.py             # synthetic generators — READ THE MODULE DOCSTRING
│   │   ├── oct_reader.py            # real Bissig OCT manifest builder + volume loader
│   │   ├── octa_reader.py           # real ROSE-1 OCTA manifest builder + image loader
│   │   ├── adni_loader.py           # real ADNIMERGE.csv loader + survival-outcome builder
│   │   ├── preprocessing.py         # normalization, slice-flattening, clinical scaling
│   │   └── splits.py                # patient-level splitting + leakage assertions
│   ├── models/
│   │   ├── clinical_baseline.py     # Model 1: logistic / Cox PH / XGBoost
│   │   ├── retina_cnn.py            # Model 2: small custom CNN (no torchvision dependency)
│   │   ├── retinal_features.py      # Model 3: classical vessel/layer features
│   │   └── fusion.py                # Model 4/5: multimodal fusion (concat or attention)
│   ├── explainability/
│   │   ├── gradcam.py               # manual Grad-CAM (hook-based, no external XAI lib)
│   │   └── feature_association.py   # saliency region -> confounder-adjusted stats
│   ├── stats/
│   │   ├── delong.py                # DeLong test for paired AUROC comparison
│   │   ├── bootstrap.py             # patient-level bootstrap CIs
│   │   ├── survival_tests.py        # log-rank test, Cox likelihood-ratio test
│   │   └── negative_controls.py     # label permutation, confounder-stripped refit
│   ├── evaluation/
│   │   └── metrics.py               # AUROC, C-index, calibration table
│   └── pipeline/                    # CLI entry points — run these, don't import models directly
│       ├── train_clinical_baseline.py
│       ├── train_retina_model.py
│       ├── train_fusion_model.py
│       ├── run_explainability.py
│       ├── run_stats_tests.py
│       └── run_leakage_audit.py
├── tests/                           # pytest, all synthetic-data-based, run on every PR
├── docs/                            # this file, DATA_ACQUISITION.md, RUNBOOK.md
├── data/{raw,processed,synthetic}/  # raw/ and processed/ are gitignored — never commit real data
├── .github/workflows/ci.yml         # runs pytest + coverage gate on every push/PR
└── .coderabbit.yaml                 # review rules tuned to this project's specific risk areas
```

## Data flow (how a real run will look once data is in place)

```
Bissig .rar / ROSE-1 .zip
        │  (manual download — see DATA_ACQUISITION.md)
        ▼
data/raw/bissig_oct/ , data/raw/rose1_octa/
        │
        ▼
data/oct_reader.py / octa_reader.py  →  manifest (patient_id, group, path, label)
        │
        ▼
pipeline/run_leakage_audit.py  →  MUST PASS before training anything
        │
        ▼
data/splits.py  →  patient-level train/test or k-fold split
        │
        ├──► models/retina_cnn.py        (Model 2)
        └──► models/retinal_features.py  (Model 3)
                    │
                    ▼
        explainability/gradcam.py → feature_association.py
                    │
                    ▼
        stats/ (DeLong, bootstrap, negative controls)


ADNIMERGE.csv
        │  (manual download — see DATA_ACQUISITION.md)
        ▼
data/adni_loader.py  →  clinical_df (age, sex, mmse, apoe4, time_to_event, converted_to_ad, ...)
        │
        ▼
models/clinical_baseline.py  (Model 1 — the benchmark everything else must beat)


UK Biobank / AlzEye (pending access)
        │
        ▼
[real loader matching synthetic_linked_multimodal_cohort's schema]
        │
        ▼
models/fusion.py  (Model 4/5 — architecture already built and integration-tested)
```

## Design principles a reviewer (you, your mentor, CodeRabbit) should hold this code to

1. **Every split is patient-level.** `data/splits.py` enforces this with
   `assert_no_patient_leakage`, tested in `tests/test_splits_no_leakage.py`.
2. **Every synthetic-data pathway says so, loudly, at runtime**, not just
   in a docstring — check for the `file=sys.stderr` warning prints in
   every `pipeline/*.py` script's `main()`.
3. **Statistics are never invented ad hoc.** DeLong, bootstrap, log-rank,
   and Cox LRT all wrap either a well-known published algorithm or an
   established `lifelines`/`scipy`/`statsmodels` implementation.
4. **Odds ratios are always per-1-SD for continuous features**, not per
   raw unit — see `explainability/feature_association.py`'s docstring for
   why this specific bug is worth knowing about (it was caught and fixed
   during initial development: a pixel-intensity feature's tiny natural
   range made per-unit odds ratios meaningless regardless of fit quality).
5. **Confounder-adjusted statistical tests need reasonable events-per-variable.**
   Fitting many covariates on a 7-8 sample fold is not a code bug, it's a
   sample-size violation — `pipeline/run_explainability.py`'s docstring
   explains the pooled-out-of-fold redesign this project uses to avoid it.
