# Clinic data specification (external test)

This sheet is for a clinician partner who agrees to share a retrospective,
de-identified export of macular OCT measurements. It is what
`src/neurovision/pipeline/run_clinic_validation.py` reads. The analysis in that
file was written and committed before any clinic data existed, so the questions
and pass/fail rules cannot be changed after the data are seen.

The study is run by the clinician under their own institution's rules and IRB.
The student never sees names, record numbers, dates or images, does not
diagnose anyone, and does not give medical information.

## What we ask for

One CSV file per OCT device model (for example, one file for Heidelberg
Spectralis and a separate file for Zeiss Cirrus). One row per eye.

| Column | Required | Allowed values | Meaning |
|---|---|---|---|
| `participant_id` | yes | any code, e.g. `P0001` | A random study code. Never the medical record number. The key linking codes to people stays with the clinic. |
| `eye` | yes | `OD`, `OS` | Right or left eye. |
| `group` | yes | `MS`, `control`, or anything else | `MS`: diagnosed relapsing or progressive MS (2017 or 2024 McDonald). `control`: no neurological disease, no glaucoma or other optic neuropathy, no retinal disease. Other rows are counted and dropped. |
| `age` | yes | whole years, 0 to 89 | Age at the scan. Anyone 90 or older is entered as 89 (HIPAA Safe Harbor). |
| `sex` | yes | `F`, `M` | Sex as recorded. |
| `device` | yes | `spectralis`, `cirrus`, or another model name | The OCT device model. One value per file. |
| `gcipl_um` | yes | 20 to 150 | Macular ganglion cell plus inner plexiform layer thickness in micrometres (see "How GC-IPL is measured"). |
| `qc_pass` | yes | `1`, `0` | 1 if the scan passes the clinic's quality check (see "Quality control"), else 0. |
| `on_history` | no | `1`, `0` | 1 if the person has ever had clinical optic neuritis in either eye. |
| `disease_duration_years` | no | number, one decimal | Years since MS diagnosis at the scan, rounded. Blank for controls. |
| `software_version` | no | text | Device software version, for the record only. |
| `signal_strength` | no | number | Device quality score (Spectralis Q, Cirrus signal strength), for the record only. |

Rules the code enforces (it stops with a message if any fail): each person has
at most one row per eye; a person's `group`, `age`, `sex`, `device`,
`on_history` and `disease_duration_years` are the same on both rows; one
device per file; every value is in its allowed range.

The scan used is each person's first eligible scan in the time window the
clinician chooses. Only one visit per person.

## How GC-IPL is measured

The built-in reference norms only apply when the number is defined the same
way as in the open data they were built from:

* **Spectralis**: mean GCL plus IPL thickness over the 6 mm ETDRS grid from the
  device's segmentation, as in Krämer et al. 2024. If the clinic reports GCL and
  IPL separately, add them. Segmentation errors corrected by hand where the
  clinic normally does this.
* **Cirrus**: the Ganglion Cell Analysis average GCIPL over the elliptical
  annulus, as in Boudriot et al. 2022.

If the clinic's definition differs, or the device is another model, the
fixed-reference test (P1) is skipped and only the clinic's own out-of-fold
norms (P2 to P4) are used. For a different definition the script is run with
`--different-definition`, decided from the clinic's description of the
measurement before the results are seen.

## Quality control

`qc_pass = 0` for scans that fail the OSCAR-IB criteria (Tewarie et al. 2012):
poor signal, wrong centration, segmentation failure, artefacts, or illumination
problems. Also `qc_pass = 0` below the manufacturer's quality threshold
(Spectralis Q below 20 is a common cut-off). The rule is set by the clinic
before the export and written down here:

> QC rule used by the clinic: ______________________

## Sample size

The plan aims for at least 82 controls and 90 people with MS on one device
(from the Wilson interval width calculations in FINDINGS_LOG.md). The code runs
on fewer, but then prints UNDERPOWERED and the result is reported as a pilot.

## De-identification (HIPAA Safe Harbor)

The file must not contain: names, addresses or any location smaller than a
state, any dates (scan, birth, diagnosis), ages over 89, phone numbers, emails,
record or account numbers, device serial numbers, images, or any other unique
code that could identify a person. Durations in whole years with one decimal
are allowed because they are not dates.

## Written certification from the data provider

Science fair rules ask for a written statement from the person supplying the
data. Suggested wording, on institution letterhead or by email:

> I certify that the data file provided to [student name] for the project
> "[title]" is de-identified under HIPAA Safe Harbor (45 CFR 164.514(b)(2)),
> that it contains no direct identifiers, and that the student has no access to
> the key linking study codes to individuals. The data were collected as part
> of routine clinical care and shared under [IRB approval / exemption number,
> or "the institution's policy for de-identified data"].
>
> Name, title, institution, date, signature

## AI tools

Please tell us whether your institution allows the de-identified file to be
processed with AI tools. If not, the student runs the pre-written code on
their own computer with no AI tool involved and reports only the printed
summary numbers.

## What comes back to the clinic

The script prints only summary numbers (counts, specificity, sensitivity,
AUROC with intervals). No row-level data leave the analysis. The clinician
sees the results before anything is shared and is offered co-authorship on any
write-up.
