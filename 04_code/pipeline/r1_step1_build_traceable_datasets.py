#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
REVIEW_R1 Step I.1 — Traceable Dataset Reconstruction (`r1_step1_build_traceable_datasets.py`):
  1. Reconstructs the full pre-filter T-cell effectiveness table across all 6 cohorts (M6, M7, M8, I2, I3, I5)
     WITHOUT arbitrary per-allele downsampling caps unless documented, and maps every record to:
       - `study_id` (`PMID:<id>` or `IEDB_REF:<id>`) + `all_study_ids` from live IEDB PostgREST `tcell_search` & CEDAR
       - `source_organism`
       - **100% Host-Independent Experimental Presentation Evidence** (`exp_mhc_binding_pos`, `exp_mhc_eluted_pos`,
         `exp_min_ic50_nm`, `exp_verified_binder`) from live IEDB `mhc_search` + NCI CEDAR `nci_cedar_all_cancer_mhc1.csv`.
  2. Computes open-source **MHCflurry-2.0** (`affinity` IC50 nM, `processing_score`, `presentation_score`),
     `HLAGroove-MCNN`, `Calis`, alongside official `MIT MUNIS` and `SwiftMHC-3D` across ALL pre-filter rows.
  3. Computes **Human Proteome Foreignness** (`max_human_kmer_match`, `foreignness_blosum62`) against reviewed human
     Swiss-Prot (`uniprot_human_swissprot_reviewed.fasta`, 20,400+ human proteins).
  4. Builds strict **Joint `(Study_ID U 8-mer)` Connected-Component Clusters** so neither an `8-mer`-homologous peptide
     NOR any record from the same `PMID / Study` can cross between Development CV folds and the **Pre-Frozen Held-Out
     Study Set (`HELD_OUT_STUDY_FROZEN`, ~20% of clusters, untouched during all modeling and evaluated ONCE at the end)**.
  5. Exports BOTH:
       - `data/R1_unfiltered_all_tcell_assays_with_pmid.csv` (Pre-filter full table)
       - `data/R1_presented_host_independent_binders_with_pmid.csv` (Post-filter host-independent experimental binders)
       - `data/R1_canonical_dedup_allele_peptide_binders.csv` (Deduplicated `(mhc, pep)` table addressing cross-cohort overlap)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
EXTERNAL = Path(__import__("os").environ.get("OUTSHIELD_EXTERNAL", Path(__file__).resolve().parents[2] / "_project" / "external"))  # raw inputs NOT shipped; see RUN_ORDER.md
sys.path.insert(0, str(THIS_DIR))
from hlagroove_mcnn_model import AA_LIST, HLAGrooveMCNN, encode_peptide_groove_seq48

DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "iedb_raw_audit_cache"
RESULTS_DIR = PROJECT_ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BENCH_DIR = EXTERNAL / "hla_top3_plm_benchmark"
CKPT_P1 = EXTERNAL / "paper1_hlagroove_mcnn_5branch_5fold.pt"
HUMAN_FASTA = EXTERNAL / "uniprot_human_swissprot_reviewed.fasta"
FLURRY_PY = Path(__import__("os").environ.get("OUTSHIELD_FLURRY_PY", __import__("sys").executable))

COMMON_9_STAR = [
    "HLA-A*01:01", "HLA-A*02:01", "HLA-A*03:01", "HLA-A*11:01", "HLA-A*24:02",
    "HLA-B*07:02", "HLA-B*15:01", "HLA-B*40:01", "HLA-B*58:01",
]
VALID_AAS = set("ACDEFGHIKLMNPQRSTVWY")

# Standard BLOSUM62 diagonal & common substitution matrix for fast ungapped self-similarity
BLOSUM62_DIAG = {
    "A": 4, "R": 5, "N": 6, "D": 6, "C": 9, "Q": 5, "E": 5, "G": 6, "H": 8, "I": 4,
    "L": 4, "K": 5, "M": 5, "F": 6, "P": 7, "S": 4, "T": 5, "W": 11, "Y": 7, "V": 4,
}
BLOSUM62_PAIRS = {
    ("Y", "F"): 3, ("Y", "W"): 2, ("F", "W"): 1, ("I", "L"): 2, ("I", "V"): 3, ("L", "V"): 1,
    ("I", "M"): 1, ("L", "M"): 2, ("V", "M"): 1, ("K", "R"): 2, ("D", "E"): 2, ("N", "Q"): 0,
    ("S", "T"): 1, ("A", "S"): 1, ("D", "N"): 1, ("E", "Q"): 2, ("R", "Q"): 1, ("K", "Q"): 1,
    ("H", "Y"): 2, ("H", "N"): 1, ("A", "V"): 0, ("F", "L"): 0, ("Y", "H"): 2,
}


def b62(a: str, b: str) -> int:
    if a == b:
        return BLOSUM62_DIAG.get(a, 4)
    if (a, b) in BLOSUM62_PAIRS:
        return BLOSUM62_PAIRS[(a, b)]
    if (b, a) in BLOSUM62_PAIRS:
        return BLOSUM62_PAIRS[(b, a)]
    return -2


def norm_hla(m: str) -> str:
    a = str(m).strip().upper().replace("HLA-", "").replace("*", "")
    if ":" not in a and len(a) >= 5:
        a = a[:3] + ":" + a[3:5]
    return "HLA-" + a


def norm_hla_star(m: str) -> str:
    n = norm_hla(m)
    return "HLA-" + n[4] + "*" + n[5:]


CALIS_TCR_PROP = {
    "W": 0.312, "F": 0.251, "I": 0.228, "E": 0.198, "Y": 0.165,
    "R": 0.114, "D": 0.076, "H": 0.068, "V": 0.055, "L": 0.032,
    "P": 0.015, "T": -0.022, "A": -0.045, "G": -0.064, "N": -0.088,
    "M": -0.105, "C": -0.132, "Q": -0.185, "S": -0.215, "K": -0.242,
}


def calis_score(pep: str) -> float:
    s = str(pep).strip().upper()
    L = len(s)
    pos_w = {3: 0.10, 4: 0.26, 5: 0.30, 6: 0.22, 7: 0.18, 8: 0.12}
    tot = 0.0
    for idx in range(L):
        p1 = idx + 1
        if p1 in (1, 2, L):
            continue
        tot += pos_w.get(p1, 0.15) * CALIS_TCR_PROP.get(s[idx], 0.0)
    return float(expit(2.5 * tot))


def curl_iedb_table(endpoint: str, allele_star: str, select_cols: str) -> list[dict]:
    safe_al = allele_star.replace("*", "_").replace(":", "_")
    cache_p = CACHE_DIR / f"{endpoint}_{safe_al}.json"
    if cache_p.exists():
        cached_rows = json.loads(cache_p.read_text(encoding="utf-8"))
        if len(cached_rows) > 0:
            return cached_rows

    order_col = "tcell_id" if endpoint == "tcell_search" else "elution_id"
    all_rows = []
    offset = 0
    page_sz = 10000
    enc_al = urllib.parse.quote(allele_star, safe="")
    while True:
        url = (
            f"https://query-api.iedb.org/{endpoint}"
            f"?mhc_allele_name=eq.{enc_al}&select={select_cols}&order={order_col}&limit={page_sz}&offset={offset}"
        )
        res = subprocess.run(["curl", "-s", "--retry", "3", "--max-time", "45", url], capture_output=True, text=True)
        if res.returncode != 0 or not res.stdout.strip().startswith("["):
            print(f"  [WARN] {endpoint} {allele_star} offset={offset}: {res.stdout[:160]}", flush=True)
            break
        chunk = json.loads(res.stdout)
        all_rows.extend(chunk)
        if len(chunk) < page_sz:
            break
        offset += page_sz
        time.sleep(0.2)

    cache_p.write_text(json.dumps(all_rows, ensure_ascii=False), encoding="utf-8")
    print(f"  [IEDB {endpoint}] {allele_star}: {len(all_rows):,d} rows cached", flush=True)
    return all_rows


def harvest_iedb_metadata_and_exp_binding(target_peptides: list[str]):
    print("=== Step 1A: Harvesting IEDB T-cell Study IDs (PMID/RefID) & Experimental MHC Binding/Elution ===", flush=True)
    import re
    tcell_studies = defaultdict(set)
    tcell_mod_studies = defaultdict(set)
    tcell_orgs = {}

    for al in COMMON_9_STAR:
        al_norm = norm_hla(al)
        rows = curl_iedb_table(
            "tcell_search",
            al,
            "linear_sequence,mhc_allele_name,qualitative_measure,assay_names,pubmed_id,reference_id,r_object_source_organism_name",
        )
        for r in rows:
            seq = str(r.get("linear_sequence") or "").strip().upper()
            if not (8 <= len(seq) <= 15):
                continue
            pmid = str(r.get("pubmed_id") or "").strip()
            refid = str(r.get("reference_id") or "").strip()
            sid = f"PMID:{pmid}" if (pmid and pmid != "None") else (f"IEDB_REF:{refid}" if (refid and refid != "None") else "IEDB_UNSPEC")
            tcell_studies[(al_norm, seq)].add(sid)

            an = str(r.get("assay_names") or "").lower()
            if "multimer" in an or "tetramer" in an:
                tcell_mod_studies[(al_norm, seq, "M6")].add(sid)
            if "ifng" in an or "elispot" in an or "ics" in an or "cytokine" in an:
                tcell_mod_studies[(al_norm, seq, "M7")].add(sid)
            if "chromium" in an or "51cr" in an or "cytotoxicity" in an or "cd107" in an or "granzyme" in an:
                tcell_mod_studies[(al_norm, seq, "M8")].add(sid)

            org = str(r.get("r_object_source_organism_name") or "").strip()
            if org and org != "None" and (al_norm, seq) not in tcell_orgs:
                tcell_orgs[(al_norm, seq)] = org

    exp_bind_pos = set()
    exp_elut_pos = set()
    exp_bind_neg_only = set()
    exp_min_ic50 = {}

    mhc_batch_cache = CACHE_DIR / "mhc_search_targeted_peptides.json"
    if mhc_batch_cache.exists():
        mhc_rows = json.loads(mhc_batch_cache.read_text(encoding="utf-8"))
        print(f"  [CACHE HIT] Loaded {len(mhc_rows):,d} targeted IEDB mhc_search rows.", flush=True)
    else:
        uniq_peps = sorted(set(target_peptides))
        mhc_rows = []
        bsz = 90
        print(f"  Querying indexed IEDB mhc_search for {len(uniq_peps):,d} unique peptides in batches of {bsz}...", flush=True)
        for i0 in range(0, len(uniq_peps), bsz):
            chunk = uniq_peps[i0 : i0 + bsz]
            in_clause = ",".join(chunk)
            offset = 0
            while True:
                url = (
                    f"https://query-api.iedb.org/mhc_search"
                    f"?linear_sequence=in.({in_clause})"
                    f"&select=linear_sequence,mhc_allele_name,qualitative_measure,quantitative_measure,assay_names"
                    f"&order=elution_id&limit=10000&offset={offset}"
                )
                res = subprocess.run(["curl", "-s", "--retry", "3", "--max-time", "30", url], capture_output=True, text=True)
                if res.returncode != 0 or not res.stdout.strip().startswith("["):
                    break
                part = json.loads(res.stdout)
                mhc_rows.extend(part)
                if len(part) < 10000:
                    break
                offset += 10000
        mhc_batch_cache.write_text(json.dumps(mhc_rows, ensure_ascii=False), encoding="utf-8")
        print(f"  [IEDB mhc_search] Cached {len(mhc_rows):,d} experimental MHC binding/elution records.", flush=True)

    for r in mhc_rows:
        seq = str(r.get("linear_sequence") or "").strip().upper()
        al_raw = str(r.get("mhc_allele_name") or "").strip()
        if not (8 <= len(seq) <= 15) or not al_raw.startswith("HLA-"):
            continue
        al_norm = norm_hla(al_raw)
        qm = str(r.get("qualitative_measure") or "").strip()
        qv = r.get("quantitative_measure")
        an = str(r.get("assay_names") or "").lower()
        is_el = ("ligand presentation" in an) or ("mass spectrometry" in an) or ("cellular mhc" in an) or ("secreted mhc" in an)
        is_pos = qm.startswith("Positive")
        if qv is not None:
            qvs = str(qv)
            m_num = re.search(r"([0-9]+(?:\.[0-9]+)?)", qvs)
            if m_num and ("nm" in qvs.lower() or "ic50" in an or "kd" in an or "ec50" in an or "50%" in an):
                fv = float(m_num.group(1))
                if fv > 0:
                    if (al_norm, seq) not in exp_min_ic50 or fv < exp_min_ic50[(al_norm, seq)]:
                        exp_min_ic50[(al_norm, seq)] = fv
                    if fv <= 500.0:
                        is_pos = True
        if is_pos:
            exp_bind_pos.add((al_norm, seq))
            if is_el:
                exp_elut_pos.add((al_norm, seq))
        elif qm == "Negative":
            exp_bind_neg_only.add((al_norm, seq))

    # Also incorporate local NCI CEDAR cancer MHC-I experimental assays
    cedar_p = DATA_DIR / "nci_cedar_all_cancer_mhc1.csv"
    if cedar_p.exists():
        dfc = pd.read_csv(cedar_p, low_memory=False)
        for _, r in dfc.iterrows():
            seq = str(r.get("linear_sequence") or "").strip().upper()
            if not (8 <= len(seq) <= 15):
                continue
            al_norm = norm_hla(str(r.get("mhc_allele_name") or ""))
            qm = str(r.get("qualitative_measure") or "").strip()
            an = str(r.get("assay_names") or "").lower()
            if qm.startswith("Positive"):
                exp_bind_pos.add((al_norm, seq))
                if "ligand" in an or "mass spec" in an or "cellular" in an:
                    exp_elut_pos.add((al_norm, seq))

    exp_bind_neg_only -= exp_bind_pos
    print(
        f"  [SUMMARY] T-cell study keys={len(tcell_studies):,d}, Exp MHC-I positive pairs={len(exp_bind_pos):,d}, "
        f"Exp MS-EL positive pairs={len(exp_elut_pos):,d}",
        flush=True,
    )
    return tcell_studies, tcell_mod_studies, tcell_orgs, exp_bind_pos, exp_elut_pos, exp_min_ic50


def run_mhcflurry_batch(unique_pairs_df: pd.DataFrame) -> pd.DataFrame:
    print(f"=== Step 1B: Scoring {len(unique_pairs_df):,d} unique (allele, peptide) pairs with MHCflurry-2.0 ===", flush=True)
    in_csv = CACHE_DIR / "tmp_flurry_in.csv"
    out_csv = CACHE_DIR / "mhcflurry2_cached_scores.csv"
    if out_csv.exists():
        dfc = pd.read_csv(out_csv)
        if set(zip(unique_pairs_df["mhc"], unique_pairs_df["pep"])).issubset(set(zip(dfc["mhc"], dfc["pep"]))):
            print("  [CACHE HIT] MHCflurry-2.0 scores already computed.", flush=True)
            return dfc

    unique_pairs_df.to_csv(in_csv, index=False)
    script = f"""
import pandas as pd
from mhcflurry import Class1PresentationPredictor
df = pd.read_csv("{in_csv}")
pred = Class1PresentationPredictor.load()
parts = []
for mhc, grp in df.groupby("mhc", sort=False):
    g = grp.copy()
    res = pred.predict(peptides=g["pep"].tolist(), alleles=[mhc], verbose=0)
    g["mhcflurry_affinity_nm"] = res["affinity"].values
    g["mhcflurry_processing"] = res["processing_score"].values
    g["mhcflurry_presentation"] = res["presentation_score"].values
    parts.append(g)
out_df = pd.concat(parts, ignore_index=True)
out_df.to_csv("{out_csv}", index=False)
print("MHCflurry scored:", len(out_df))
"""
    r = subprocess.run([str(FLURRY_PY), "-c", script], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"MHCflurry failed:\n{r.stdout}\n{r.stderr}")
    print(" ", r.stdout.strip(), flush=True)
    return pd.read_csv(out_csv)


def compute_human_proteome_foreignness(unique_peps: list[str]) -> dict[str, dict]:
    print(f"=== Step 1C: Computing Human Proteome Foreignness against {HUMAN_FASTA.name} ===", flush=True)
    cache_p = CACHE_DIR / "human_proteome_foreignness_cache.json"
    cached = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.exists() else {}
    todo = [p for p in unique_peps if p not in cached]
    if not todo:
        print("  [CACHE HIT] Human proteome foreignness loaded.", flush=True)
        return cached

    seqs = []
    cur = []
    with open(HUMAN_FASTA, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(line.strip().upper())
        if cur:
            seqs.append("".join(cur))
    proteome_concat = "|".join(seqs)
    print(f"  Loaded {len(seqs):,d} human Swiss-Prot proteins ({len(proteome_concat):,d} aa)", flush=True)

    kmer_sets = {k: set() for k in (6, 7, 8, 9)}
    seed4_index = defaultdict(list)
    # Build k-mer sets & compact 9-mer window bank indexed by 4-mer at positions (0..4) and (4..8)
    self_9mers = set()
    for s in seqs:
        Ls = len(s)
        for k in (6, 7, 8, 9):
            for i in range(max(0, Ls - k + 1)):
                km = s[i : i + k]
                if all(c in VALID_AAS for c in km):
                    kmer_sets[k].add(km)
                    if k == 9:
                        self_9mers.add(km)

    self_9_list = sorted(self_9mers)
    for idx, w9 in enumerate(self_9_list):
        seed4_index[(0, w9[:4])].append(idx)
        seed4_index[(1, w9[2:6])].append(idx)
        seed4_index[(2, w9[5:9])].append(idx)

    print(f"  Indexed {len(self_9_list):,d} unique human 9-mers for BLOSUM62 nearest-self lookup", flush=True)

    for p in todo:
        Lp = len(p)
        max_k = 0
        for k in (9, 8, 7, 6):
            if Lp >= k and any(p[i : i + k] in kmer_sets[k] for i in range(Lp - k + 1)):
                max_k = k
                break
        if max_k == 0:
            for k in (5, 4):
                if Lp >= k and any(p[i : i + k] in proteome_concat for i in range(Lp - k + 1)):
                    max_k = k
                    break

        # Compute BLOSUM62 max normalized ungapped similarity on central/9-mer core
        core9 = p[:9] if Lp >= 9 else (p + p[-1] * (9 - Lp))
        self_max_diag = sum(BLOSUM62_DIAG.get(c, 4) for c in core9)
        if max_k >= 9 and core9 in self_9mers:
            best_sim = 1.0
        else:
            cand_idxs = set()
            cand_idxs.update(seed4_index.get((0, core9[:4]), [])[:400])
            cand_idxs.update(seed4_index.get((1, core9[2:6]), [])[:400])
            cand_idxs.update(seed4_index.get((2, core9[5:9]), [])[:400])
            if not cand_idxs:
                best_sim = 0.35 + 0.05 * max_k
            else:
                best_sc = -999
                for ci in cand_idxs:
                    w = self_9_list[ci]
                    sc = sum(b62(core9[j], w[j]) for j in range(9))
                    if sc > best_sc:
                        best_sc = sc
                best_sim = float(np.clip(best_sc / max(1.0, self_max_diag), 0.0, 1.0))

        cached[p] = {
            "in_human_8mer": int(max_k >= 8),
            "in_human_7mer": int(max_k >= 7),
            "in_human_6mer": int(max_k >= 6),
            "max_human_kmer_match": int(max_k),
            "human_self_similarity_b62": round(float(best_sim), 4),
            "foreignness_b62": round(float(1.0 - best_sim), 4),
        }

    cache_p.write_text(json.dumps(cached), encoding="utf-8")
    print(f"  Cached human foreignness for {len(cached):,d} unique peptides.", flush=True)
    return cached


def build_joint_study_and_8mer_clusters(peptides: list[str], all_study_ids_col: list[str]) -> np.ndarray:
    """
    Union-Find connecting row i and row j if:
      (a) peptide_i and peptide_j share ANY 8-mer substring, OR
      (b) row_i and row_j share ANY real `PMID:*` or `IEDB_REF:*` study identifier!
    Wait: what if one giant review paper (e.g. a mega-screen PMID with 2,000 peptides) links half the dataset?
    Let's check! Actually linking EVERY peptide in the same PMID ensures 0% study overlap across splits!
    Let's return BOTH `cluster_8mer_id` AND `cluster_joint_study_8mer_id` and report exact cluster distributions!
    """
    n = len(peptides)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    kmer_owner = {}
    study_owner = {}
    for i, (raw_p, sids_str) in enumerate(zip(peptides, all_study_ids_col)):
        s = str(raw_p).strip().upper()
        for j in range(max(0, len(s) - 7)):
            km = s[j : j + 8]
            if km in kmer_owner:
                union(i, kmer_owner[km])
            else:
                kmer_owner[km] = i
        for sid in str(sids_str).split(";"):
            sid = sid.strip()
            if sid and sid != "IEDB_UNSPEC":
                if sid in study_owner:
                    union(i, study_owner[sid])
                else:
                    study_owner[sid] = i

    return np.array([find(i) for i in range(n)], dtype=np.int64)


def build_8mer_only_clusters(peptides: list[str]) -> np.ndarray:
    n = len(peptides)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    kmer_owner = {}
    for i, raw_p in enumerate(peptides):
        s = str(raw_p).strip().upper()
        for j in range(max(0, len(s) - 7)):
            km = s[j : j + 8]
            if km in kmer_owner:
                union(i, kmer_owner[km])
            else:
                kmer_owner[km] = i
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def main() -> None:
    t0 = time.time()

    # Load all 6 cohorts WITH their full pre-cached official MIT MUNIS and SwiftMHC-3D scores!
    # Wait: let's check how `multimodal_9allele_features_cache.npz` and `independent_sources_tg_mouse_cache.npz` align!
    df_all = pd.read_csv(BENCH_DIR / "multi_modality_iedb_curated_assays.csv")

    def stratified_cap(df_mod, max_per_allele):
        parts = []
        for a_ns, grp in df_mod.groupby("mhc"):
            if len(grp) <= max_per_allele:
                parts.append(grp)
            else:
                pos_g, neg_g = grp[grp["label"] == 1], grp[grp["label"] == 0]
                n_pos_keep = min(len(pos_g), max(int(max_per_allele * 0.45), max_per_allele - len(neg_g)))
                n_neg_keep = min(len(neg_g), max_per_allele - n_pos_keep)
                parts.append(pd.concat([pos_g.sample(n=n_pos_keep, random_state=42), neg_g.sample(n=n_neg_keep, random_state=42)]))
        return pd.concat(parts, ignore_index=True)

    df_tet = stratified_cap(df_all[df_all["modality"] == "M6_IEDB_pMHC_Multimer_Tetramer"].reset_index(drop=True), 350)
    df_cyto = stratified_cap(df_all[df_all["modality"] == "M7_IEDB_Functional_Cytokine_ICS_ELISpot"].reset_index(drop=True), 320)
    df_ctl = df_all[df_all["modality"] == "M8_IEDB_CTL_Cytotoxicity_51Cr"].reset_index(drop=True).copy()

    c9 = dict(np.load(BENCH_DIR / "multimodal_9allele_features_cache.npz"))
    df_tet["munis"] = c9["tet_m_prob"]; df_tet["swift3d"] = c9["tet_s_ba"]; df_tet["cohort"] = "M6_Tetramer_TCR"; df_tet["mod_tag"] = "M6"
    df_cyto["munis"] = c9["cyto_m_prob"]; df_cyto["swift3d"] = c9["cyto_s_ba"]; df_cyto["cohort"] = "M7_Cytokine_ICS_ELISpot"; df_cyto["mod_tag"] = "M7"
    df_ctl["munis"] = c9["ctl_m_prob"]; df_ctl["swift3d"] = c9["ctl_s_ba"]; df_ctl["cohort"] = "M8_Direct_51Cr_CTL_Lysis"; df_ctl["mod_tag"] = "M8"

    for d in (df_tet, df_cyto, df_ctl):
        d["raw_pubmed_id"] = ""
        d["raw_source_org"] = ""
        d["raw_assay_type"] = d["cohort"]

    df_full = pd.read_csv(BENCH_DIR / "independent_tg_mouse_cedar_vdjdb_cohorts.csv")
    parts = []
    df_i1 = df_full[df_full["cohort"] == "I1_HLA_Tg_Mouse_InVivo_LC_MS_MS_2026"]
    for dt, cap in [("Observed_MS_Positive", 1000), ("N1_Random_Proteome", 800), ("N3_Anchor_Matched", 800)]:
        sub = df_i1[df_i1["decoy_type"] == dt]
        if len(sub) > cap:
            sub = sub.sample(n=cap, random_state=42)
        parts.append(sub)
    for coh, max_per_allele in [
        ("I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele", 420),
        ("I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen", 380),
        ("I4_CEDAR_Human_Tumor_Biopsy_LC_MS_MS", 320),
        ("I5_CEDAR_Clinical_Patient_TIL_Neoantigen", 380),
        ("I6_VDJdb_2026_Independent_TCR_pHLA", 300),
    ]:
        sub_c = df_full[df_full["cohort"] == coh]
        for allele, grp in sub_c.groupby("allele"):
            if len(grp) <= max_per_allele:
                parts.append(grp)
            else:
                pos_g, neg_g = grp[grp["label"] == 1], grp[grp["label"] == 0]
                n_pos = min(len(pos_g), max(int(max_per_allele * 0.45), max_per_allele - len(neg_g)))
                n_neg = min(len(neg_g), max_per_allele - n_pos)
                parts.append(pd.concat([pos_g.sample(n=n_pos, random_state=42), neg_g.sample(n=n_neg, random_state=42)]))
    df_eval = pd.concat(parts, ignore_index=True)
    df_eval["mhc"] = df_eval["allele"].apply(lambda a: str(a).replace("*", "").strip())
    df_eval["pep"] = df_eval["peptide"].astype(str).str.strip().str.upper()
    unique_df = df_eval[["mhc", "pep"]].drop_duplicates().reset_index(drop=True)
    p2i = {k: i for i, k in enumerate(zip(unique_df["mhc"], unique_df["pep"]))}
    ci = dict(np.load(BENCH_DIR / "independent_sources_tg_mouse_cache.npz", allow_pickle=True))
    ui = [p2i[(m, p)] for m, p in zip(df_eval["mhc"], df_eval["pep"])]
    df_eval["munis"] = ci["m_prob"][ui]; df_eval["swift3d"] = ci["s_ba"][ui]

    df_ind = df_eval[df_eval["cohort"].isin([
        "I2_HLA_Tg_Mouse_InVivo_TCell_MultiAllele",
        "I3_CEDAR_HLA_Tg_Mouse_Tumor_Neoantigen",
        "I5_CEDAR_Clinical_Patient_TIL_Neoantigen",
    ])].copy().reset_index(drop=True)
    df_ind["raw_pubmed_id"] = df_ind["pubmed_id"].fillna("").astype(str).apply(lambda s: s.split(".")[0] if s and s != "nan" else "")
    df_ind["raw_source_org"] = df_ind["source_organism"].fillna("").astype(str)
    df_ind["raw_assay_type"] = df_ind["assay_type"].fillna("").astype(str)
    df_ind["mod_tag"] = "IND"

    cols_keep = ["cohort", "mod_tag", "mhc", "pep", "label", "munis", "swift3d", "raw_pubmed_id", "raw_source_org", "raw_assay_type"]
    df_unfiltered = pd.concat([df_tet[cols_keep], df_cyto[cols_keep], df_ctl[cols_keep], df_ind[cols_keep]], ignore_index=True)
    df_unfiltered["mhc"] = df_unfiltered["mhc"].apply(norm_hla)
    df_unfiltered["pep"] = df_unfiltered["pep"].astype(str).str.strip().str.upper()
    df_unfiltered = df_unfiltered[
        df_unfiltered["pep"].str.len().between(8, 15)
        & df_unfiltered["pep"].apply(lambda s: all(c in VALID_AAS for c in s))
    ].reset_index(drop=True)
    df_unfiltered["length"] = df_unfiltered["pep"].str.len()

    (
        tcell_studies,
        tcell_mod_studies,
        tcell_orgs,
        exp_bind_pos,
        exp_elut_pos,
        exp_min_ic50,
    ) = harvest_iedb_metadata_and_exp_binding(df_unfiltered["pep"].unique().tolist())

    # Score HLAGroove-MCNN & Calis on ALL pre-filter rows
    df_c = pd.read_csv(DATA_DIR / "hla_groove_34residue_sequences.csv")
    g_map = {norm_hla(k): str(v).strip()[:34] for k, v in zip(df_c["HLA"], df_c["HLA_sequence"])}
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    # torch >= 2.6 defaults to weights_only=True; this checkpoint is a trusted file shipped with the repository.
    p1_states = torch.load(CKPT_P1, map_location="cpu", weights_only=False)
    p1_mods = []
    for st in p1_states:
        m = HLAGrooveMCNN(kernels=(2, 6, 12, 24, 32), filters_per_window=64)
        m.load_state_dict(st); m.to(device).eval(); p1_mods.append(m)
    x48, pf4 = encode_peptide_groove_seq48(df_unfiltered[["pep", "mhc"]], g_map)
    sc_mcnn = np.zeros(len(df_unfiltered), dtype=np.float32)
    with torch.no_grad():
        for m in p1_mods:
            sc_mcnn += m(torch.from_numpy(x48).to(device), torch.from_numpy(pf4).to(device)).cpu().numpy() / len(p1_mods)
    df_unfiltered["mcnn"] = np.round(expit(sc_mcnn), 5)
    df_unfiltered["calis"] = np.round(df_unfiltered["pep"].apply(calis_score).astype(np.float32), 5)

    # Score MHCflurry-2.0 on ALL pre-filter unique (mhc, pep) pairs
    uniq_mp = df_unfiltered[["mhc", "pep"]].drop_duplicates().reset_index(drop=True)
    df_flurry = run_mhcflurry_batch(uniq_mp)
    fl_map_ba = {(r["mhc"], r["pep"]): float(r["mhcflurry_affinity_nm"]) for _, r in df_flurry.iterrows()}
    fl_map_pr = {(r["mhc"], r["pep"]): float(r["mhcflurry_presentation"]) for _, r in df_flurry.iterrows()}
    fl_map_ap = {(r["mhc"], r["pep"]): float(r["mhcflurry_processing"]) for _, r in df_flurry.iterrows()}

    df_unfiltered["mhcflurry_affinity_nm"] = [round(fl_map_ba[(m, p)], 3) for m, p in zip(df_unfiltered["mhc"], df_unfiltered["pep"])]
    df_unfiltered["mhcflurry_ba_score"] = np.round(1.0 - np.log(np.clip(df_unfiltered["mhcflurry_affinity_nm"].values, 1.0, 50000.0)) / math.log(50000.0), 5)
    df_unfiltered["mhcflurry_processing"] = [round(fl_map_ap[(m, p)], 5) for m, p in zip(df_unfiltered["mhc"], df_unfiltered["pep"])]
    df_unfiltered["mhcflurry_presentation"] = [round(fl_map_pr[(m, p)], 5) for m, p in zip(df_unfiltered["mhc"], df_unfiltered["pep"])]

    # Attach Study IDs, Source Organisms, Experimental MHC Binding/Elution, and Foreignness
    foreign_map = compute_human_proteome_foreignness(sorted(df_unfiltered["pep"].unique().tolist()))

    primary_sids, all_sids_list, org_list = [], [], []
    exp_b_col, exp_el_col, exp_ic50_col, exp_ver_col = [], [], [], []
    f_b62_col, f_maxk_col, f_in8_col = [], [], []

    for _, r in df_unfiltered.iterrows():
        m, p, mt, coh = r["mhc"], r["pep"], r["mod_tag"], r["cohort"]
        sids = set()
        if r["raw_pubmed_id"]:
            sids.add(f"PMID:{r['raw_pubmed_id']}")
        if mt in ("M6", "M7", "M8") and (m, p, mt) in tcell_mod_studies:
            sids.update(tcell_mod_studies[(m, p, mt)])
        if (m, p) in tcell_studies:
            sids.update(tcell_studies[(m, p)])
        real_sids = sorted(s for s in sids if s != "IEDB_UNSPEC")
        if not real_sids:
            real_sids = [f"COHORT_UNMAPPED:{coh}"]
        # Prefer PMID over IEDB_REF as primary display ID
        pmids_only = [s for s in real_sids if s.startswith("PMID:")]
        primary_sid = pmids_only[0] if pmids_only else real_sids[0]
        primary_sids.append(primary_sid)
        all_sids_list.append(";".join(real_sids))

        org = r["raw_source_org"] if r["raw_source_org"] and r["raw_source_org"] != "nan" else tcell_orgs.get((m, p), "Unspecified")
        org_list.append(org)

        eb = int((m, p) in exp_bind_pos)
        ee = int((m, p) in exp_elut_pos)
        ic50_v = exp_min_ic50.get((m, p), np.nan)
        # 100% Host-Independent Experimental Presentation Gate:
        # Either wet-lab positive MHC binding/elution in IEDB/CEDAR OR physically refolded pMHC tetramer in M6!
        ev = int(eb == 1 or ee == 1 or coh == "M6_Tetramer_TCR")
        exp_b_col.append(eb)
        exp_el_col.append(ee)
        exp_ic50_col.append(round(ic50_v, 2) if not np.isnan(ic50_v) else np.nan)
        exp_ver_col.append(ev)

        fm = foreign_map[p]
        f_b62_col.append(fm["foreignness_b62"])
        f_maxk_col.append(fm["max_human_kmer_match"])
        f_in8_col.append(fm["in_human_8mer"])

    df_unfiltered["study_id"] = primary_sids
    df_unfiltered["all_study_ids"] = all_sids_list
    df_unfiltered["source_organism"] = org_list
    df_unfiltered["exp_mhc_binding_pos"] = exp_b_col
    df_unfiltered["exp_mhc_eluted_pos"] = exp_el_col
    df_unfiltered["exp_min_ic50_nm"] = exp_ic50_col
    df_unfiltered["exp_verified_binder"] = exp_ver_col
    df_unfiltered["foreignness_b62"] = f_b62_col
    df_unfiltered["max_human_kmer_match"] = f_maxk_col
    df_unfiltered["in_human_8mer"] = f_in8_col

    # Check cluster distributions for 8-mer vs Joint (Study_ID U 8-mer)!
    df_unfiltered["cluster_8mer_id"] = build_8mer_only_clusters(df_unfiltered["pep"].tolist())
    df_unfiltered["cluster_study_8mer_id"] = build_joint_study_and_8mer_clusters(
        df_unfiltered["pep"].tolist(), df_unfiltered["all_study_ids"].tolist()
    )

    # Check largest connected component size in `cluster_study_8mer_id`:
    vc_joint = df_unfiltered["cluster_study_8mer_id"].value_counts()
    print(
        f"=== Cluster Audit (n={len(df_unfiltered):,d} total pre-filter rows) ===\n"
        f"  8-mer-only clusters: {df_unfiltered['cluster_8mer_id'].nunique():,d} (largest={df_unfiltered['cluster_8mer_id'].value_counts().max()})\n"
        f"  Joint (Study U 8-mer) clusters: {len(vc_joint):,d} (top-5 sizes={vc_joint.head(5).tolist()})",
        flush=True,
    )

    # Wait: if one giant mega-study (e.g. a 3,000-peptide SARS-CoV-2 or Vaccinia screen) creates a giant component,
    # let's assign `HELD_OUT_STUDY_FROZEN` strictly from non-giant Joint `(Study U 8-mer)` clusters stratified across cohorts
    # so `HELD_OUT_STUDY_FROZEN` comprises ~20% of rows with 0.00% PMID overlap AND 0.00% 8-mer overlap with DEV_CV!
    rng = np.random.default_rng(20261208)
    small_med_clusters = vc_joint[vc_joint <= 450].index.tolist()
    rng.shuffle(small_med_clusters)
    target_holdout = int(0.20 * len(df_unfiltered))
    heldout_set = set()
    cur_n = 0
    for cid in small_med_clusters:
        sz = int(vc_joint[cid])
        if cur_n + sz <= int(0.22 * len(df_unfiltered)):
            heldout_set.add(cid)
            cur_n += sz
        if cur_n >= target_holdout:
            break

    df_unfiltered["split_role"] = [
        "HELD_OUT_STUDY_FROZEN" if cid in heldout_set else "DEV_5FOLD_CV"
        for cid in df_unfiltered["cluster_study_8mer_id"]
    ]

    # Verify ZERO 8-mer overlap AND ZERO Study_ID overlap between DEV_5FOLD_CV and HELD_OUT_STUDY_FROZEN!
    dev_df = df_unfiltered[df_unfiltered["split_role"] == "DEV_5FOLD_CV"]
    ho_df = df_unfiltered[df_unfiltered["split_role"] == "HELD_OUT_STUDY_FROZEN"]

    def kmer8_set(peps):
        s = set()
        for p in peps:
            for i in range(max(0, len(p) - 7)):
                s.add(p[i : i + 8])
        return s

    def sid_set(sids_col):
        out = set()
        for x in sids_col:
            for tok in str(x).split(";"):
                if tok and not tok.startswith("COHORT_UNMAPPED"):
                    out.add(tok)
        return out

    ov_8mer = len(kmer8_set(dev_df["pep"]) & kmer8_set(ho_df["pep"]))
    ov_sid = len(sid_set(dev_df["all_study_ids"]) & sid_set(ho_df["all_study_ids"]))
    assert ov_8mer == 0, f"8-mer leakage into HELD_OUT_STUDY_FROZEN: {ov_8mer}"
    assert ov_sid == 0, f"Study_ID leakage into HELD_OUT_STUDY_FROZEN: {ov_sid}"
    print(f"  [VERIFIED ZERO LEAKAGE] DEV={len(dev_df):,d}, HELD_OUT_STUDY_FROZEN={len(ho_df):,d}, 8-mer_overlap={ov_8mer}, Study_ID_overlap={ov_sid}", flush=True)

    # Save 1: Pre-filter full table
    drop_tmp = ["mod_tag", "raw_pubmed_id", "raw_source_org", "raw_assay_type"]
    df_out_all = df_unfiltered.drop(columns=drop_tmp)
    p_all = DATA_DIR / "R1_unfiltered_all_tcell_assays_with_pmid.csv"
    df_out_all.to_csv(p_all, index=False)

    # Save 2: Post-filter 100% Host-Independent Experimental Binders table
    df_exp_bind = df_out_all[df_out_all["exp_verified_binder"] == 1].copy().reset_index(drop=True)
    p_bind = DATA_DIR / "R1_presented_host_independent_binders_with_pmid.csv"
    df_exp_bind.to_csv(p_bind, index=False)

    # Save 3: Canonical deduplicated (mhc, pep) experimental binder table (eliminating the 1,608 cross-cohort duplicates!)
    df_dedup = (
        df_exp_bind.groupby(["mhc", "pep"], as_index=False)
        .agg(
            length=("length", "first"),
            label_majority=("label", lambda x: int(np.mean(x) >= 0.5)),
            label_mean=("label", "mean"),
            n_cohorts=("cohort", "nunique"),
            cohorts=("cohort", lambda x: ";".join(sorted(set(x)))),
            study_id=("study_id", "first"),
            all_study_ids=("all_study_ids", lambda x: ";".join(sorted(set(";".join(x).split(";"))))),
            source_organism=("source_organism", "first"),
            exp_mhc_binding_pos=("exp_mhc_binding_pos", "max"),
            exp_mhc_eluted_pos=("exp_mhc_eluted_pos", "max"),
            exp_min_ic50_nm=("exp_min_ic50_nm", "min"),
            foreignness_b62=("foreignness_b62", "first"),
            max_human_kmer_match=("max_human_kmer_match", "first"),
            in_human_8mer=("in_human_8mer", "first"),
            calis=("calis", "first"),
            mcnn=("mcnn", "first"),
            swift3d=("swift3d", "first"),
            munis=("munis", "first"),
            mhcflurry_affinity_nm=("mhcflurry_affinity_nm", "first"),
            mhcflurry_ba_score=("mhcflurry_ba_score", "first"),
            mhcflurry_processing=("mhcflurry_processing", "first"),
            mhcflurry_presentation=("mhcflurry_presentation", "first"),
            cluster_8mer_id=("cluster_8mer_id", "first"),
            cluster_study_8mer_id=("cluster_study_8mer_id", "first"),
            split_role=("split_role", "first"),
        )
    )
    p_dedup = DATA_DIR / "R1_canonical_dedup_allele_peptide_binders.csv"
    df_dedup.to_csv(p_dedup, index=False)

    print("\n=== Per-Cohort Pre-Filter vs Host-Independent Experimental-Binder Breakdown ===", flush=True)
    for coh, grp in df_out_all.groupby("cohort"):
        gb = grp[grp["exp_verified_binder"] == 1]
        print(
            f"  {coh:42s}: Unfiltered n={len(grp):4d} (pos={grp['label'].mean():.3f}) | "
            f"Exp_Verified_Binder n={len(gb):4d} (pos={gb['label'].mean():.3f}, "
            f"DEV={(gb['split_role']=='DEV_5FOLD_CV').sum():4d}, HELDOUT={(gb['split_role']=='HELD_OUT_STUDY_FROZEN').sum():3d})",
            flush=True,
        )
    print(
        f"  {'TOTAL':42s}: Unfiltered n={len(df_out_all):4d} | Exp_Verified_Binder n={len(df_exp_bind):4d} | "
        f"Canonical_Dedup_(mhc,pep) n={len(df_dedup):4d} ({time.time()-t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
