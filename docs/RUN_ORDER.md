# Run order (scripts import each other by their ORIGINAL file names, so do not rename them)
1. r1_step1_build_traceable_datasets.py        - builds 10,879 / 6,176 datasets, graph split, proteome dissimilarity (code name: foreignness)
2. r1_step2_pdb_crystals_and_tcr_contact_prior.py - 538 pMHC-I + 150 TCR-pMHC-I crystals, SASA, contact prior
3. r1_step3_and_step4_ladder_and_comparisons.py - Stage-A, nine-step model series (code name: rung), MHCflurry comparisons (code name: host), frozen set
4. r4_step1_complete_r3_r4_analyses.py          - paired neoantigens, PTM, calibration
5. r5_step1_complete_r5_analyses.py             - six neoantigen variants, exposure controls
6. r6_step1_submission_readiness_lock.py        - LOSO / concordance
7. r8_step1_bidirectional_dissociation_and_tier_cis.py - same-row tiers, bootstrap CIs
Helper modules (imported, not run directly): hlagroove_mcnn_model.py, r2_step1_*, r2_step4_*, r4_step2_*, r5_step2_*

## Paths
No machine-specific paths remain. First run:
    python scripts/setup_project_view.py --force     # builds disposable OutShield/_project/ (copies, so curated files are never overwritten)
Environment variables (optional):
    OUTSHIELD_PROJECT   project root (default: OutShield/_project)
    OUTSHIELD_EXTERNAL  raw inputs NOT shipped (default: _project/external)
    OUTSHIELD_FLURRY_PY python of the MHCflurry environment (default: current interpreter)
Steps 1-3 need non-shipped raw inputs in _project/external/: IEDB/CEDAR exports, UniProt Swiss-Prot FASTA,
PDB scripts/structures, ESM cache, MCNN checkpoint. Steps 4-7 run from the shipped CSVs (r8 tested here).
MUNIS/SwiftMHC scores are read from precomputed files (no wrapper shipped).
scripts/legacy_not_used/reproduce_tables_1_to_6.py belongs to an earlier MS-EL/ELISpot manuscript (reads T1_dataset_splits_and_leakage_manifest.csv); it does not build this paper's tables.
