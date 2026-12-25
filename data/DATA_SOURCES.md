# Data sources and terms of reuse

The code in this repository is released under the MIT licence (see `LICENSE`). That licence does not cover the data files in this folder. The files are derived from public records, and the terms and credit requirements of each source apply.

## What the tables contain

The benchmark tables hold, for each assay record, the HLA allele, the peptide, a binary T-cell outcome, the PubMed ID of the source study (`study_id`, written like `PMID:38608022`), flags for binding or elution evidence, and columns we computed or obtained from published predictors (proteome dissimilarity, clusters, split roles and predictor scores). They are not copies of the database exports. Assay descriptions, free-text fields and curated reference lists are not included. The IEDB and CEDAR export versions and dates were not recorded when the data were built.

Of the 10,879 assay rows in `R1_unfiltered_all_tcell_assays_with_pmid.csv`, 2,828 come from the two CEDAR cohorts (`I5_CEDAR_Clinical_Patient_TIL_Neoantigen` and `I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen`).

## Credit

If you reuse these tables, please credit IEDB and CEDAR and the authors of the original studies, whose PubMed IDs are in `study_id`.

- IEDB: Vita R, Blazeska N, Marrama D, et al. The Immune Epitope Database (IEDB): 2024 update. Nucleic Acids Res. 2025;53(D1):D436-D443. doi:10.1093/nar/gkae1092
- CEDAR: Kosaloglu-Yalcin Z, et al. The Cancer Epitope Database and Analysis Resource (CEDAR). Nucleic Acids Res. 2023;51(D1):D845-D852 (published online October 2022). doi:10.1093/nar/gkac902

## What the sources say

IEDB. Its terms-of-use page says that government information on the site is in the public domain and may be freely distributed and copied, that NIAID places no restrictions on use or distribution, and it asks for acknowledgement. The same page notes that material contributed by others may be protected by copyright. Its citation page asks users to cite both the entry authors and IEDB, and states a Creative Commons Attribution 4.0 licence. A data.gov catalogue entry lists a different licence (ODbL 1.0); we could not confirm that on IEDB's own pages.

CEDAR. We did not find a separate terms-of-use page for CEDAR. Its home page carries machine-readable metadata that declares the Creative Commons Attribution 4.0 licence, the same licence that IEDB states, and the site describes itself as a companion to IEDB, built on the same infrastructure. We have not confirmed these terms with the CEDAR team.

These pages were read in December 2026 from a stored copy, so the wording may have changed. Please check the current terms of each source before you reuse the tables.

## Other sources

The crystal-structure tables (solvent accessibility and TCR contacts), the protein sequences used for proteome dissimilarity and the HLA groove sequences come from the RCSB Protein Data Bank, UniProtKB/Swiss-Prot and IPD-IMGT/HLA. We have not reviewed their terms here.

The predictor columns (`munis`, `swift3d`, `mcnn`, `calis` and `mhcflurry_*`) hold scores from published tools. We have not reviewed whether the licences of those tools say anything about redistributing their scores.
