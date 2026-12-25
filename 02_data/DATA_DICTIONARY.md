# 02_data
| File | Rows | Use |
|---|---|---|
| R1_unfiltered_all_tcell_assays_with_pmid.csv | 10,879 | all allele-matched T-cell assays (pre-filter) |
| R1_presented_host_independent_binders_with_pmid.csv | 6,176 | verified binders; split_role (DEV 5,407 / FROZEN 769); dev_cv_fold_id (-1 = frozen, 0-4 = DEV folds); dev_study_cluster_id |
| R1_canonical_dedup_allele_peptide_binders.csv | 4,858 | unique (allele, peptide); 631 frozen |
| R4_paired_mutant_vs_wildtype_neoantigens.csv | 6,742 | 1:1 missense neoantigen / wild-type pairs, 234 studies |
| R1_expanded_pmhc1_crystal_sasa_residues.csv | 5,050 | 538 pMHC-I crystals, residue SASA |
| R1_same_peptide_diff_allele_crystals.csv | 1,084 | 50 peptides in 2+ alleles (82 pairs) |
| R1_tcr_pmhc1_crystal_cdr_contacts.csv | 1,427 | 150 ternary crystals, CDR contacts (40 overlap the 538; 43 duplicate allele-peptide entries) |
| hla_groove_34residue_sequences.csv | 115 | HLA groove pseudosequences |
Note: this binder CSV is the nested-package version WITH fold columns (the standalone data zip lacked them).
