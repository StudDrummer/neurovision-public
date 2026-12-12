# Software environments

Two environments produced the logged results.

## Mac (FINDINGS_LOG sections 1-8)

Conda environment `neurovision` on an Apple-silicon MacBook Pro, Python 3.11, with `requirements.txt` installed (FINDINGS_LOG header, run of 2026-10-07; torch 2.14.1 at that time). The `pip freeze` of that environment, recorded on 2026-10-29, is in `docs/mac_neurovision_env.txt`. It was taken after the runs, so a library updated in between would not show; torch 2.14.1 matches the log header. The exact Python patch version was not recorded.

The `pip freeze` sent on 2026-10-21 came from the conda `base` environment, not from `neurovision`. It differs in several analysis libraries (pandas 2.3.3, scikit-learn 1.8.0, statsmodels 0.14.6, numpy 2.4.5, lifelines 0.30.3, torch 2.13.0), so it is not used as the record.

## Cloud (FINDINGS_LOG sections 9-12)

The Claude Code cloud container, Linux x86_64, Python 3.11.17. Exact versions are in `requirements-lock.txt`.

Before any new analysis ran there, the cloud environment was checked against the Mac results:
- `run_normative_gcipl_zscore` reproduced every number in section 8 exactly.
- The GCIPL-alone repeated-CV AUROCs reproduced to three decimals: He 2019 0.744, Krämer 0.684, Boudriot 2022 0.682 (section 11).

These checks show the logged results do not depend on which of the two environments ran them.
