# OutwardShield-HLA

Code, derived data and result tables for a leakage-controlled, within-study evaluation of T-cell response prediction for HLA class I peptides. OutwardShield-HLA is a benchmark and evaluation protocol that compares pooled and within-study performance on identical rows. The name refers to the hypothesis that outward-facing, T-cell-receptor-exposed peptide residues carry information about T-cell recognition beyond presentation strength. We test that hypothesis and report what the data support.

Paper: *to be added when available (title, DOI).* Version of this repository: *to be tagged at submission.*

## Main findings

The numbers below are from the development set (29 studies, 2,188 verified binders) unless stated otherwise. Within-study AUROC is the row-weighted mean of per-study AUROCs on the same rows as the pooled AUROC.

1. **Proteome dissimilarity is predictive only when studies are pooled.** Its AUROC is 0.624 pooled and 0.502 within studies. A score that used only the mean proteome dissimilarity of each row's study gave a pooled AUROC of 0.645, so the pooled signal can come from study composition.
2. **MHCflurry-2.0 presentation scores keep a within-study signal.** Within-study AUROC is 0.673, which is 0.171 above proteome dissimilarity (row-weighted), and MHCflurry-2.0 is higher in 24 of the 29 studies. On the six frozen held-out studies it is 0.575, which is too few studies to confirm the direction.
3. **No exposure-specific gain was found.** Adding the exposure model changed the within-study AUROC by +0.0123 (95% CI -0.0038 to +0.0305), and a position-shuffled exposure changed it by +0.0136. The paired difference between true and shuffled exposure was -0.0013 (-0.0109 to +0.0088). This covers this exposure model and design only. It does not rule out a role for exposure in T-cell recognition.

Among six single-substitution variants on paired mutant and wild-type peptides, one was positive (+0.0071 AUROC; familywise-adjusted one-sided P = 0.042; the simultaneous 95% interval includes zero). Treat it as exploratory.

## Repository layout

| Folder | Contents |
|---|---|
| `data/` | Derived datasets (8 CSV files), `DATA_DICTIONARY.md` and `DATA_SOURCES.md` |
| `results/` | Result tables and master summaries |
| `figures/` | Vector figures (pdf, svg, png) |
| `scripts/pipeline/` | Analysis scripts |
| `scripts/figures/` | Figure scripts |
| `scripts/utils/` | Checks, controls and sensitivity analyses |
| `scripts/weights/` | Frozen Stage-A exposure model (SHA-256 `e4c45f98c165d5285b7efff24d9ee2af5bf83af8a0b9ecc28ed928b17d2e9f1f`; check with `scripts/utils/check_stageA_weights.py`) |
| `docs/` | `RUN_ORDER.md`: order of the scripts and environment variables |
| `tests/` | `pytest` checks of the headline numbers and the repository structure |

Some file and column names use earlier terms: "foreignness" means proteome dissimilarity, "host" means MHCflurry presentation, and "rung" means a step of the nine-step model series. They are kept so that scripts and result files match.

## Quick check (no raw data needed)

```bash
python scripts/setup_project_view.py --force      # builds a disposable _project/ working copy
export OUTSHIELD_PROJECT=$PWD/_project PYTHONPATH=$PWD/scripts/pipeline
python scripts/utils/verify_headline_numbers.py   # runs in seconds
pytest -q tests                                   # needs pytest, numpy, pandas, scikit-learn
python scripts/pipeline/r8_step1_bidirectional_dissociation_and_tier_cis.py
python scripts/pipeline/r13_step1_exposure_contrasts_10k.py
```

- The first check should report no study or 8-mer overlap between the development and held-out sets. On the 29-study tier, it should show MHCflurry presentation at 0.644 pooled and 0.673 within study, and proteome dissimilarity at 0.624 pooled and 0.502 within study.
- The `r8` script regenerates `R8_T1a_bidirectional_dissociation_and_tier_cis.csv` and `R8_tier4_within_study_hla_contrast.json` with seed 42.
- The `r13` script regenerates `R13_exposure_contrasts_10k.csv` (all exposure contrasts, 10,000 study-cluster bootstrap resamples, seed 20261222) from `R5_row_level_oof_exposure_controls_dev_and_heldout.csv`.

## What can and cannot be rerun

| Steps | Runs from this repository? |
|---|---|
| Quick check, `r8`, `r13`, tables and figures from the shipped CSV files (pipeline steps 4 to 7) | Yes |
| Pipeline steps 1 to 3 (building the datasets, crystal structure features, Stage-A training) | No. They need raw inputs that are not shipped: IEDB and CEDAR exports, the UniProt Swiss-Prot FASTA, PDB structures and an ESM cache |
| MUNIS and SwiftMHC scores | Read from precomputed files. No wrapper code is shipped |

See `docs/RUN_ORDER.md` for the order and the environment variables (`OUTSHIELD_PROJECT`, `OUTSHIELD_EXTERNAL`, `OUTSHIELD_FLURRY_PY`).

Scripts import each other by their file names, so do not rename them. The table-text generators (`r2_step4`, `r4_step2`, `r5_step2`) contain wording from earlier drafts and are kept for provenance. Use the result files in `results/` as the source of numbers.

## Data

The datasets in `data/` are derived from public records in IEDB, CEDAR, the RCSB Protein Data Bank, UniProtKB and IPD-IMGT/HLA. Columns and row counts are described in `data/DATA_DICTIONARY.md`. The tables hold derived records (allele, peptide, outcome, the PubMed ID of the source study and computed columns), not raw database exports. Sources, how to credit them and the reuse terms we found are in `data/DATA_SOURCES.md`. If you reuse the tables, please credit IEDB, CEDAR and the authors of the original studies. The IEDB and CEDAR export versions and dates were not recorded when the data were built. The licence below applies to the code only.

## Software versions

Package versions are listed in `requirements.txt` (Python 3.11.15). The MHCflurry models are downloaded separately with `mhcflurry-downloads`. The stored MHCflurry scores are consistent with MHCflurry download release 2.3.0 (versions 2.3.14 and 2.5.45 of the package reproduce them); the exact release behind them is not proven. The predictor-overlap check (`scripts/utils/predictor_overlap.py`, `predictor_overlap_followup.py`) matches binders against the curated training tables of MHCflurry download release 2.3.0 (`mhcflurry-downloads fetch data_curated`; the tables read are `curated_training_data.csv.bz2`, `.affinity`, `.mass_spec`, `.no_additional_ms` and `ms.by_pmid.csv.bz2`). It covers MHCflurry only; overlap with the MUNIS training data was not measured.

## Licence and citation

The code is released under the MIT licence (see `LICENSE`). See `CITATION.cff` for how to cite this repository; it will be updated with the paper details when they are available.

## Contact

Corresponding author: Yu-Yen Ou, Department of Computer Science and Engineering, Yuan Ze University, Chung-Li 32003, Taiwan (yien@saturn.yzu.edu.tw).
