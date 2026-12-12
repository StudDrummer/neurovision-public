# NeuroVision

Analysis code for testing whether retinal optical coherence tomography (OCT)
layer measurements carry information about neurological disease.

The project began with Alzheimer's disease and was then applied to multiple
sclerosis, using a public Johns Hopkins MS OCT dataset and the published
Krämer et al. (2024) dataset (Nature Communications, doi:10.1038/s41467-024-49309-7).
It also includes an exploratory check on a public schizophrenia-spectrum OCT dataset.

## What is in this repository

- `src/neurovision/data/`: readers for each dataset's file format
- `src/neurovision/models/`: clinical baselines, retinal CNNs, a frozen RETFound encoder, classical layer-thickness features
- `src/neurovision/stats/`: DeLong tests, bootstrap confidence intervals, permutation tests, multiple-comparison correction, normative z-scores
- `src/neurovision/pipeline/`: one script per analysis
- `tests/`: automated tests, run on synthetic data
- `figures/`: group-level figures and a group-level summary table from open datasets
- `prototype/`: a small GC-IPL calculator page

## No data is included

This repository contains code only. No participant-level data, images or
identifiers are included. Controlled-access data (for example ADNI) must be
requested from the data owners and used under their data use agreements.
Open datasets can be downloaded from their original sources; see
`docs/DATA_ACQUISITION.md`. Analyses of the A4/LEARN study are not included
in this public release.

## Running the tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest tests/
```

Scripts run on synthetic data when real data is not present and print a
"SYNTHETIC" warning. Numbers from synthetic runs are not results.

## Author

Rushil Mohan (@StudDrummer), with mentorship from Dr. Manoj P. Samanta
(Coding4Medicine).

## License

MIT
