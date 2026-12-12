# Data Acquisition

Verified July 12-13, 2026. Re-check links if this file is more than a few
months old — dataset hosting occasionally moves.

## Where real data actually lives — NOT inside this repo

Real data is never committed to or stored inside this repository, and it
does not live under `data/raw/` either (that path is only a default/
fallback in `config.py` for tooling, not where files are actually kept).
On every machine that works on this project, real datasets live outside
git entirely, at:

```
~/neurovision_data/<dataset_name>/
```

e.g.:

```
~/neurovision_data/adni/            <- ADNIMERGE.csv, MEDHIST.csv, VITALS.csv
~/neurovision_data/bissig_oct/      <- Dryad OCT archive contents
~/neurovision_data/rose1_octa/      <- ROSE-1 OCTA dataset
```

**Look here first** in any future session before assuming a dataset is
missing or needs re-downloading — check `~/neurovision_data/<dataset_name>/`
before checking `data/raw/` or asking the user to re-acquire it. Pass the
real path explicitly to the relevant loader/CLI flag (e.g. `--adnimerge
~/neurovision_data/adni/ADNIMERGE.csv`); nothing in this repo assumes data
lives at a fixed in-repo path.

## Step 1: UK Biobank — register now, apply later

UK Biobank is **not accepting new data applications** as of this writing;
they state new applications will reopen "in late 2026" following a
platform overhaul. You cannot use this as a near-term data source. Do
this now so you're ready the moment applications reopen:

1. Go to the UK Biobank Access Management System (AMS) and register (free).
2. Use a long-term, non-institutional email address.
3. Upload a CV/institute-profile link.
4. Complete the MRC "Confidentiality and Data Protection in Health
   Research" quiz (required, valid 12 months).
5. If you have a mentor with a research institution affiliation, register
   them too — the student discounted access fee (£500 vs. full price)
   **requires both the student and a supervisor to be listed** on the
   application.

Do not wait on this for your August milestone — it is a parallel track.

## Step 2: Bissig et al. OCT dataset — usable TODAY, no application

Real, open, direct-download files. No login, no request form.

- Dataset page: https://datadryad.org/dataset/doi:10.5061/dryad.msbcc2ftc
- **Do not `curl` the direct download link** — Dryad's download endpoint blocks
  non-browser requests (confirmed: both a plain `curl` and this project's
  own fetch tool were blocked by it). Open the dataset page above in an
  actual browser and click **"Download full dataset"** or the
  `OCT__FOR_DRYAD_2020-03MAR-08.rar` link directly (843.52 MB, newer than
  the Nov 2019 version).
- Contents: OCT scans from 14 early-onset Alzheimer's patients, 14
  age-matched healthy controls, ~8-9 healthy young adults, and 3 patients
  with anti-aquaporin-4 antibodies.
- Citation: Bissig D, Zhou C, Le V, Bernard J (2020). A practical
  approach to functional optical coherence tomography shows abnormal
  retinal responses in Alzheimer's disease [dataset]. Dryad.
  https://doi.org/10.5061/dryad.msbcc2ftc

**CONFIRMED real archive structure** (from an actual extraction on
2026-07-13 — this replaced an earlier, wrong guess in this file):

```
data/raw/bissig_oct/
  [[[OCT RAW FOR DRYAD]]][2020-01JAN-16]/    <- wrapper folder, exact name may vary by version
    AD057/   AD362/   ... (14 total)          <- AD prefix = Alzheimer's disease (primary group)
    CO015/   CO091/   ... (14 total)          <- CO prefix = healthy Control (primary group)
    AQ599/   AQ730/   AQ795/                  <- AQ prefix = anti-aquaporin-4 (EXCLUDE from primary analysis)
    YA209/   YA226/   YA226_for_Experiment_2/  <- YA prefix = young adult (EXCLUDE; note the
    ...                                            "_for_Experiment_2" suffix marks a SECOND
                                                   scan of the SAME person, not a different person)
    _PROCESSING_EXAMPLE01/                     <- original authors' R scripts (reference only)
```

Each patient folder contains **ANALYZE 7.5 binary image pairs** (`.hdr` +
`.img`) — NOT ENVI text headers or `.tif`/`.png` files as earlier
versions of this doc assumed. ANALYZE 7.5 is a well-documented, fixed
348-byte binary header format (the same convention later extended into
NIfTI). This was confirmed by decoding the actual raw bytes of a real
header file and cross-checking the resulting dimensions against the real
`.img` file size — an exact match (2851 × 90 × 5 × 4 bytes = 5,131,800
bytes, matching the real file precisely). For each patient:
- `<ID>_LIGHT.hdr`/`.img`, `<ID>_DARK.hdr`/`.img` — raw stimulus conditions
- `<ID>_LIGHT_MARKED.*` — boundary-annotated (used by the original authors'
  own layer-extraction pipeline; not raw pixel input)
- `_flat_<ID>_LIGHT/DARK.*` — retina-flattened
- `_flat-normed_<ID>_LIGHT/DARK.*` — flattened AND normalized (closest to
  what the paper itself analyzed; this is what `oct_reader.py` loads by default)
- `<ID>.xlsx`, `FILE INFO.txt`, `exclusions_for_<ID>.txt` — metadata

`src/neurovision/data/oct_reader.py` has been rewritten and verified against
this real structure — it recursively finds AD/CO/AQ/YA-prefixed folders,
parses the ANALYZE binary headers, and reads the raw volumes (each
patient's confirmed real shape is a genuine multi-slice volume, e.g.
AD057 is 5 slices × 90 × 2851 pixels). It's unit-tested against the exact
real dimensions (`tests/test_oct_reader.py`) and cross-verified via a
real-scale smoke test.

**Disk space note:** the uncompressed dataset is several GB (much bigger
than the 843MB archive) — make sure you have at least ~15GB free before
extracting, or extraction will fail partway through with "Could not create
directory" / "Failed to write to file" errors (this is a disk-space
symptom, not a corrupted download).

## Step 3: ROSE-1 OCTA dataset — quick access request, not instant

- Zenodo record: https://zenodo.org/records/12775880 (restricted access —
  fill out the on-page request form; typically approved within days, no
  institutional review required, academic-use-only license)
- Mirror/official page: https://imed.nimte.ac.cn/dataofrose.html
- Contents: 117 OCTA en-face images from 39 subjects (26 Alzheimer's
  disease, 13 healthy controls per the paper), with centerline- and
  pixel-level vessel annotations.
- Citation: Ma Y, Hao H, Xie J, et al. (2021). ROSE: A Retinal
  OCT-Angiography Vessel Segmentation Dataset and New Model. IEEE
  Transactions on Medical Imaging.
- **The 26 AD / 13 HC diagnosis split above is NOT in the public Zenodo
  release**, despite the paper stating diagnosis labels are included.
  Confirmed exhaustively on 2026-08-06 against the actual downloaded
  archive at `~/neurovision_data/rose1_octa/` (all 614 files checked —
  every filename, every subfolder name, and every file's raw bytes via
  `strings` for embedded metadata): every file is a `.tif` or `.png`
  image; there is no `.csv`/`.txt`/`.json`/`.mat`/labels file anywhere,
  no README, no LICENSE; every filename is an opaque sequential number
  (`01.tif`..`30.tif`/`01.tif`..`09.tif` per layer/split, or
  `<N>_OD/OS_SVP.png` for ROSE-2) with no AD/HC/diagnosis token anywhere
  in any path. This matches (and re-confirms from scratch)
  `octa_reader.py`'s own "CONFIRMED REAL LAYOUT" docstring finding — see
  that file for why `build_rose1_layer_manifest` returns `label=None`
  for every row rather than guessing a split from `train`/`test`
  (that's a segmentation-benchmark split, not a diagnosis split).
  Getting real AD/HC labels for this dataset would require contacting
  the ROSE-1 authors directly for a subject-list/labels file — it is
  not obtainable from the public download.

Submit the access request today — treat approval as a few-day
turnaround, not instant, when planning your week. Once you have the
files, place them at:

```
data/raw/rose1_octa/
```

`src/neurovision/data/octa_reader.py` scans this folder the same
adjustable way as the OCT reader — check its `ManifestBuildError`
messages if the archive layout doesn't match the default assumption.

## Step 4: ADNI — real application, ~2 week review, no retina

ADNI does not provide retinal imaging (this was a correction to the
original project blueprint — verify this yourself by browsing ADNI's
data dictionary if in doubt). It provides exactly what Model 1 (clinical
baseline) needs.

1. Go to https://adni.loni.usc.edu, create an LONI IDA account.
2. Submit the ADNI Data Use Agreement and access request. Review is
   typically completed within about two weeks by ADNI's Data Sharing and
   Publications Committee.
3. Once approved, download from the LONI IDA:
   - `ADNIMERGE.csv` (core longitudinal clinical/cognitive/diagnosis/APOE table)
   - `MEDHIST.csv` (medical history — diabetes, cardiovascular history, smoking)
   - `VITALS.csv` (vitals — for BMI/blood pressure-derived hypertension flag)
4. Place `ADNIMERGE.csv` anywhere convenient and pass its path to
   `src/neurovision/data/adni_loader.py` / the `--adnimerge` flag on
   `pipeline/train_clinical_baseline.py`.
5. `adni_loader.py` is written against ADNIMERGE's real, documented
   column names (RID, AGE, PTGENDER, PTEDUCAT, MMSE, APOE4, DX_bl, DX,
   VISCODE, EXAMDATE, plus the UCSF FreeSurfer volumetrics Hippocampus/
   Ventricles/WholeBrain/Entorhinal/Fusiform/MidTemp/ICV — confirmed
   present in a real downloaded ADNIMERGE.csv on 2026-08-02). If ADNI has
   renamed a column in your export (happens occasionally across
   ADNI1/GO/2/3/4), the loader raises `AdniSchemaError` telling you to
   check `raw.columns.tolist()` and update `ADNIMERGE_COLUMN_MAP`.
6. MEDHIST/VITALS are not yet wired into `adni_loader.py` — do that once
   downloaded (merge on RID before building the outcome table), since
   `diabetes`/`hypertension`/`cardiovascular_history`/`smoking`/`bmi`
   currently come only from the synthetic generator's schema, not real
   ADNI, until this merge is added.
7. **MRI download is DICOM, not NIfTI** (confirmed directly against a
   real MPRAGE download, 2026-08-03 — an earlier version of this doc and
   of `adni_mri_reader.py` wrongly assumed/claimed NIfTI without ever
   checking). Structure:
   ```
   <raw_dir>/<PTID>/MPRAGE/<date_time>/<Image_ID>/<~100-200 .dcm files, one per slice>
   ```
   `adni_mri_reader.py` reads this directly via `pydicom` (added to
   `requirements.txt`, replacing the unused `nibabel` dependency) — one
   whole `Image_ID` directory is one scan, sorted into a volume by each
   slice's `InstanceNumber`, with `RescaleSlope`/`RescaleIntercept`
   applied. Verified end-to-end against
   `~/neurovision_data/adni_mri_v2/` (22 real patients, 5,160 real .dcm
   files): 17/22 patients loaded and cross-referenced against a real
   `ADNIMERGE.csv` successfully via `build_real_adni_mri_cohort`.

## Step 5: Large-N candidates (parallel tracks, not August dependencies)

- **AlzEye** (Moorfields/UCL, 353,157 participants): no public
  self-service application found — pursue via your mentor's institutional
  network if they have UK ophthalmology/neurology contacts; treat as a
  warm-introduction path, not a form to fill out.
- **ARIAS** (Atlas of Retinal Imaging in Alzheimer's Study, N≈330,
  purpose-built for AD retinal biomarkers): the founding protocol paper
  states an intent to make this public after initial analyses. Confirm
  current release status directly by searching for recent ARIAS
  publications or contacting the study team — status may have changed
  since this was last checked.

## What to do the moment any of these arrives

Nothing in `src/neurovision/models/` or `src/neurovision/stats/` needs to
change. Only the *loading call* at the top of the relevant
`pipeline/*.py` script changes, from a `synthetic_*` function to a real
manifest/loader call. That is the entire point of how this repo is built.
