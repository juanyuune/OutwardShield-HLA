#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
REVIEW_R1 Step I.2 — Expanded PDB pMHC-I Crystal SASA & Independent PDB TCR-pMHC-I Contact Prior
(`r1_step2_pdb_crystals_and_tcr_contact_prior.py`):
  Uses the official `pdb-database` skill scripts (`fetch_pdb_metadata.py` and `download_coordinate_files.py`)
  on the 1,469 human beta2-microglobulin / HLA-I PDB entries (`rcsb_b2m_entries.json`) to:
    1. Curate all non-redundant high-resolution (<= 3.0 A) canonical 8-15mer human `pMHC-I` crystal complexes
       AND all non-redundant human `TCR-pMHC-I` ternary crystal complexes (plus ALL same-peptide / different-allele
       crystallographic pairs!).
    2. Match each crystal's alpha1/alpha2 heavy-chain sequence at the 34 polymorphic groove positions to assign
       exact 4-digit HLA alleles and 34-residue groove sequences directly from atomic coordinates.
    3. Compute Shrake-Rupley solvent-accessible surface area (`Bio.PDB.SASA.ShrakeRupley`) on the isolated
       `(HLA heavy chain + beta2m + peptide)` assembly (stripping any bound TCR/receptor chains so outward exposure
       is never artificially occluded) -> `data/R1_expanded_pmhc1_crystal_sasa_residues.csv`.
    4. Compute exact `< 4.5 A` heavy-atom TCR-to-peptide contact frequencies across all solved `TCR-pMHC-I` ternary
       complexes -> `data/R1_tcr_pmhc1_crystal_cdr_contacts.csv` & `results/R1_pdb_tcr_contact_prior_summary.json`
       (completely independent of T-cell effectiveness labels!).
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, Structure
from Bio.PDB.SASA import ShrakeRupley

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__import__("os").environ.get("OUTSHIELD_PROJECT", Path(__file__).resolve().parents[2] / "_project"))
EXTERNAL = Path(__import__("os").environ.get("OUTSHIELD_EXTERNAL", Path(__file__).resolve().parents[2] / "_project" / "external"))  # raw inputs NOT shipped; see RUN_ORDER.md
DATA_DIR = PROJECT_ROOT / "data"
PDB_DIR = DATA_DIR / "pdb_crystals"
RESULTS_DIR = PROJECT_ROOT / "results"
SCRATCH_DIR = EXTERNAL / "scratch"
PDB_SKILL_SCRIPTS = EXTERNAL / "pdb_database_scripts"

PDB_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALID_AAS = set("ACDEFGHIKLMNPQRSTVWY")
# Standard Gly-X-Gly maximum Reference SASA (Tien et al., PLoS ONE 2013, empirical Å²)
MAX_AA_SASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
# NetMHCpan 34 contact positions (0-based relative to SHSMRY... = IMGT pos 2..171)
GROOVE_34_IDX = [
    5, 7, 22, 43, 57, 60, 61, 64, 65, 67, 68, 71, 72, 74, 75, 78, 79,
    82, 93, 95, 97, 112, 114, 116, 141, 145, 148, 150, 154, 156, 157, 161, 165, 169,
]


def norm_hla(m: str) -> str:
    a = str(m).strip().upper().replace("HLA-", "").replace("*", "")
    if ":" not in a and len(a) >= 5:
        a = a[:3] + ":" + a[3:5]
    return "HLA-" + a


def extract_groove34_from_heavy_seq(seq: str, g_map: dict[str, str]) -> tuple[str, str, int]:
    """Locate mature HLA-I start (`SHSMRY` / `HSMRY` / `SMRY`) and extract exact 34-residue groove sequence."""
    s = str(seq).strip().upper()
    start = -1
    for motif, shift in [("GSHSMRY", 1), ("SHSMRY", 0), ("CSHSMR", 1), ("HSMRYF", -1), ("MRYF", -3)]:
        idx = s.find(motif)
        if idx >= 0:
            start = idx + shift
            break
    if start < 0 or start + 170 > len(s):
        return "HLA-A02:01", g_map["HLA-A02:01"], 0
    mature = s[start:]
    g34 = "".join(mature[i] for i in GROOVE_34_IDX)
    best_al, best_m = "HLA-A02:01", -1
    for al, ref34 in g_map.items():
        if len(ref34) == 34:
            mc = sum(c1 == c2 for c1, c2 in zip(g34, ref34))
            if mc > best_m:
                best_m, best_al = mc, al
    return best_al, g34, best_m


def fetch_all_b2m_metadata() -> list[dict]:
    meta_cache = SCRATCH_DIR / "rcsb_b2m_1469_metadata.json"
    if meta_cache.exists():
        return json.loads(meta_cache.read_text(encoding="utf-8"))

    search_res = json.loads((SCRATCH_DIR / "rcsb_b2m_entries.json").read_text(encoding="utf-8"))
    ids = [r["identifier"] for r in search_res.get("result_set", [])]
    print(f"=== Fetching GraphQL Metadata for {len(ids)} human B2M/HLA-I PDB entries via pdb-database ===", flush=True)

    all_entries = []
    batch_sz = 120
    for i0 in range(0, len(ids), batch_sz):
        chunk = ids[i0 : i0 + batch_sz]
        ids_json = json.dumps(chunk)
        gql = (
            f"{{ entries(entry_ids: {ids_json}) {{ rcsb_id struct {{ title }} exptl {{ method }} "
            f"rcsb_entry_info {{ resolution_combined }} "
            f"polymer_entities {{ rcsb_id rcsb_polymer_entity {{ pdbx_description }} "
            f"entity_poly {{ pdbx_seq_one_letter_code_can pdbx_strand_id }} }} }} }}"
        )
        out_chunk = SCRATCH_DIR / f"gql_chunk_{i0}.json"
        r = subprocess.run(
            ["uv", "run", str(PDB_SKILL_SCRIPTS / "fetch_pdb_metadata.py"), "--query", gql, "--output", str(out_chunk)],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"fetch_pdb_metadata failed on chunk {i0}:\n{r.stderr}")
        d = json.loads(out_chunk.read_text(encoding="utf-8"))
        all_entries.extend(d.get("data", {}).get("entries", []))
        out_chunk.unlink(missing_ok=True)

    meta_cache.write_text(json.dumps(all_entries), encoding="utf-8")
    print(f"  Cached metadata for {len(all_entries)} PDB entries.", flush=True)
    return all_entries


def curate_pmhc_and_tcr_entries(entries: list[dict], g_map: dict[str, str]):
    candidates = []
    for e in entries:
        pdb_id = e.get("rcsb_id", "")
        res_list = (e.get("rcsb_entry_info") or {}).get("resolution_combined") or []
        res_val = float(res_list[0]) if res_list and res_list[0] is not None else 9.9
        if res_val > 3.0:
            continue

        title = str((e.get("struct") or {}).get("title") or "")
        pents = e.get("polymer_entities") or []

        heavy_ent, b2m_ent, pep_ents, tcr_ents, other_ents = None, None, [], [], []
        for pe in pents:
            ep = pe.get("entity_poly") or {}
            seq = str(ep.get("pdbx_seq_one_letter_code_can") or "").strip().upper()
            strands = [s.strip() for s in str(ep.get("pdbx_strand_id") or "").split(",") if s.strip()]
            desc = str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "").lower()
            L = len(seq)

            if 8 <= L <= 15 and all(c in VALID_AAS for c in seq):
                pep_ents.append((seq, strands, desc))
            elif 88 <= L <= 118 and ("microglobulin" in desc or "IQRTPK" in seq):
                b2m_ent = (seq, strands, desc)
            elif 250 <= L <= 380 and ("SHSMRY" in seq or "HSMRYF" in seq or "histocompatibility" in desc or "hla" in desc or "mhc" in desc):
                # Exclude non-classical CD1 / FcRn / MICA / HLA-E/G if groove match < 22
                al, g34, mc = extract_groove34_from_heavy_seq(seq, g_map)
                if mc >= 24:
                    heavy_ent = (seq, strands, desc, al, g34, mc)
            elif 105 <= L <= 320 and any(k in desc for k in ["t-cell receptor", "t cell receptor", "tcr", "alpha chain", "beta chain", "variable"]):
                tcr_ents.append((seq, strands, desc))
            else:
                other_ents.append((seq, strands, desc))

        if heavy_ent is None or b2m_ent is None or len(pep_ents) != 1:
            continue

        pep_seq, pep_strands, _ = pep_ents[0]
        _, h_strands, _, best_al, g34, mc = heavy_ent
        _, b_strands, _ = b2m_ent

        # Classify cleanly:
        # - Free pMHC-I: zero TCR entities and zero other receptor/antibody entities
        # - Ternary TCR-pMHC-I: >= 2 TCR entities (or 1 single-chain scTCR) and zero non-TCR receptors
        has_non_tcr_binder = any(
            any(k in d for k in ["kir", "lilr", "antibody", "fab", "nanobody", "tapbpr", "tapasin", "erap", "cd8"])
            for _, _, d in other_ents
        )
        if len(tcr_ents) == 0 and len(other_ents) == 0:
            ctype = "FREE_PMHC1"
        elif len(tcr_ents) >= 1 and not has_non_tcr_binder and ("tcr" in title.lower() or "t-cell receptor" in title.lower() or "t cell receptor" in title.lower() or len(tcr_ents) >= 2):
            ctype = "TCR_PMHC1"
        else:
            continue

        tcr_strands = []
        for _, st_l, _ in tcr_ents:
            tcr_strands.extend(st_l)

        candidates.append({
            "pdb_id": pdb_id,
            "resolution": res_val,
            "complex_type": ctype,
            "mhc_allele": best_al,
            "groove_34seq": g34,
            "groove_match34": mc,
            "peptide": pep_seq,
            "length": len(pep_seq),
            "heavy_chain": h_strands[0],
            "b2m_chain": b_strands[0],
            "pep_chain": pep_strands[0],
            "tcr_chains": ";".join(tcr_strands),
            "title": title,
        })

    df_cand = pd.DataFrame(candidates).sort_values(["resolution", "pdb_id"]).reset_index(drop=True)
    print(
        f"  [CURATED] Total valid<=3.0A human HLA-I complexes={len(df_cand)} "
        f"(FREE_PMHC1={(df_cand['complex_type']=='FREE_PMHC1').sum()}, TCR_PMHC1={(df_cand['complex_type']=='TCR_PMHC1').sum()})",
        flush=True,
    )

    # Identify all peptides crystallized across >= 2 distinct HLA alleles!
    pep_alleles = df_cand.groupby("peptide")["mhc_allele"].nunique()
    multi_allele_peps = set(pep_alleles[pep_alleles >= 2].index)
    print(f"  [MULTI-ALLELE PEPTIDES IN PDB] {len(multi_allele_peps)} peptides crystallized across >=2 distinct HLA alleles!", flush=True)

    # Keep:
    #  1) Best-resolution representative of EVERY unique (complex_type, groove_34seq, peptide)
    #  2) For TCR_PMHC1, also keep distinct TCRs bound to the same pMHC (up to 3 best-resolution per pMHC so TCR repertoire diversity is captured, while avoiding 30 identical mutant structures!)
    keep_rows = []
    seen_free = set()
    tcr_counts = Counter()
    for _, r in df_cand.iterrows():
        key = (r["groove_34seq"], r["peptide"])
        if r["complex_type"] == "FREE_PMHC1":
            if key not in seen_free:
                seen_free.add(key)
                keep_rows.append(r)
        else:
            # Keep best 2 distinct TCR structures per (groove, peptide) — and ALWAYS keep if in multi_allele_peps
            cap = 3 if r["peptide"] in multi_allele_peps else 2
            if tcr_counts[key] < cap:
                tcr_counts[key] += 1
                keep_rows.append(r)

    df_sel = pd.DataFrame(keep_rows).reset_index(drop=True)
    print(
        f"  [NON-REDUNDANT SELECTED] Total={len(df_sel)} PDBs "
        f"(FREE_PMHC1={(df_sel['complex_type']=='FREE_PMHC1').sum()}, TCR_PMHC1={(df_sel['complex_type']=='TCR_PMHC1').sum()}, "
        f"unique_alleles={df_sel['mhc_allele'].nunique()}, unique_peptides={df_sel['peptide'].nunique()})",
        flush=True,
    )
    return df_sel


def ensure_cif_downloaded(pdb_ids: list[str]) -> None:
    missing = []
    for pid in pdb_ids:
        pl = pid.lower()
        cands = [
            PDB_DIR / f"{pid}.cif",
            PDB_DIR / f"{pl}.cif",
            PDB_DIR / f"{pid}.cif.gz",
            PDB_DIR / f"pdb_0000{pl}.cif.gz",
        ]
        if not any(c.exists() and c.stat().st_size > 100 for c in cands):
            missing.append(pid)
    if not missing:
        print("  [CACHE HIT] All mmCIF coordinate files already present locally.", flush=True)
        return

    print(f"=== Downloading {len(missing)} remaining mmCIF files via pdb-database download_coordinate_files.py ===", flush=True)
    r = subprocess.run(
        [
            "uv", "run", str(PDB_SKILL_SCRIPTS / "download_coordinate_files.py"),
            "--format", "mmcif", "--ids", ",".join(missing), "--output_dir", str(PDB_DIR),
        ],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(f"  [WARN] download stderr: {r.stderr[:250]}", flush=True)
    print("  Download finished.", flush=True)


def load_mmcif_model(pdb_id: str, parser: MMCIFParser):
    pl = pdb_id.lower()
    for cand in [
        PDB_DIR / f"pdb_0000{pl}.cif.gz",
        PDB_DIR / f"{pdb_id}.cif.gz",
        PDB_DIR / f"{pdb_id}.cif",
        PDB_DIR / f"{pl}.cif",
    ]:
        if cand.exists() and cand.stat().st_size > 100:
            if cand.name.endswith(".gz"):
                tmp_p = SCRATCH_DIR / f"_tmp_{pdb_id}.cif"
                with gzip.open(cand, "rt", encoding="utf-8") as fin:
                    tmp_p.write_text(fin.read(), encoding="utf-8")
                st = parser.get_structure(pdb_id, str(tmp_p))
                tmp_p.unlink(missing_ok=True)
                return st[0]
            return parser.get_structure(pdb_id, str(cand))[0]
    return None


def find_matching_peptide_chain(model, expected_pep: str, hint_chain: str):
    """Find the biological assembly chain matching expected_pep (`auth` vs `label` chain ID safe!)."""
    chains = list(model.get_chains())
    # Put hint_chain first
    chains.sort(key=lambda c: 0 if c.id == hint_chain else 1)
    for ch in chains:
        std_res = [res for res in ch if res.id[0] == " " and res.resname.strip() in AA3_TO_1]
        seq = "".join(AA3_TO_1[res.resname.strip()] for res in std_res)
        if seq == expected_pep:
            return ch, std_res
    return None, None


def find_nearest_pmhc_and_tcr_chains(model, pep_chain, pep_residues, expected_pep: str):
    """
    In multi-copy asymmetric units, pair `pep_chain` with:
      - Its physically bound HLA heavy chain (~270 aa, min CA distance < 8 A) & beta2m (~99 aa)
      - Any physically bound TCR chains (105-310 aa, not heavy/b2m, min heavy-atom distance to pMHC < 8 A)
    """
    pep_atoms = [a for r in pep_residues for a in r.get_atoms() if a.element != "H"]
    pep_coords = np.array([a.coord for a in pep_atoms], dtype=np.float32)
    pep_center = pep_coords.mean(axis=0)

    heavy_cands, b2m_cands, tcr_cands = [], [], []
    for ch in model.get_chains():
        if ch.id == pep_chain.id:
            continue
        std_res = [res for res in ch if res.id[0] == " " and res.resname.strip() in AA3_TO_1]
        L = len(std_res)
        if L < 70:
            continue
        seq = "".join(AA3_TO_1[res.resname.strip()] for res in std_res)
        ca_coords = np.array([res["CA"].coord for res in std_res if "CA" in res], dtype=np.float32)
        if len(ca_coords) == 0:
            continue
        min_d = float(np.linalg.norm(ca_coords - pep_center, axis=1).min())
        if 240 <= L <= 385 and ("SHSMRY" in seq or "HSMRY" in seq or "MRYF" in seq):
            heavy_cands.append((min_d, ch, std_res))
        elif 85 <= L <= 120 and ("IQRTP" in seq or "VYSRH" in seq):
            b2m_cands.append((min_d, ch, std_res))
        elif 100 <= L <= 320:
            tcr_cands.append((min_d, ch, std_res))

    if not heavy_cands:
        return None, None, []
    heavy_cands.sort(key=lambda x: x[0])
    if heavy_cands[0][0] > 18.0:
        return None, None, []
    heavy_ch = heavy_cands[0][1]

    b2m_ch = None
    if b2m_cands:
        b2m_cands.sort(key=lambda x: x[0])
        if b2m_cands[0][0] < 35.0:
            b2m_ch = b2m_cands[0][1]

    # TCR chains within 22 A of peptide center
    bound_tcr = [ch for d, ch, _ in tcr_cands if d < 25.0]
    return heavy_ch, b2m_ch, bound_tcr


def compute_sasa_and_tcr_contacts(df_sel: pd.DataFrame):
    parser = MMCIFParser(QUIET=True)
    sr = ShrakeRupley(n_points=64)

    sasa_rows = []
    tcr_rows = []

    for idx, r in df_sel.iterrows():
        if idx % 100 == 0:
            print(f"  [SASA/TCR Progress] {idx}/{len(df_sel)} PDB structures processed...", flush=True)
        pid = r["pdb_id"]
        pep = r["peptide"]
        model = load_mmcif_model(pid, parser)
        if model is None:
            continue

        pep_ch, pep_res = find_matching_peptide_chain(model, pep, r["pep_chain"])
        if pep_ch is None:
            continue
        heavy_ch, b2m_ch, tcr_chs = find_nearest_pmhc_and_tcr_chains(model, pep_ch, pep_res, pep)
        if heavy_ch is None:
            continue

        # Build isolated pMHC-only Structure (`heavy + b2m + peptide`, stripping any TCR chains!)
        pmhc_struct = Structure.Structure(f"{pid}_pmhc")
        pmhc_mod = Structure.Model.Model(0) if hasattr(Structure, "Model") else model.__class__(0)
        pmhc_struct.add(pmhc_mod)
        pmhc_mod.add(heavy_ch.copy())
        if b2m_ch is not None:
            pmhc_mod.add(b2m_ch.copy())
        pep_copy = pep_ch.copy()
        pmhc_mod.add(pep_copy)

        sr.compute(pmhc_struct, level="R")
        pep_copy_res = [res for res in pep_copy if res.id[0] == " " and res.resname.strip() in AA3_TO_1]

        # Also compute free isolated peptide SASA
        free_struct = Structure.Structure(f"{pid}_pep")
        free_mod = model.__class__(0)
        free_struct.add(free_mod)
        pep_free = pep_ch.copy()
        free_mod.add(pep_free)
        sr.compute(free_struct, level="R")
        pep_free_res = [res for res in pep_free if res.id[0] == " " and res.resname.strip() in AA3_TO_1]

        L = len(pep)
        # Precollect TCR heavy-atom coordinates if TCR_PMHC1
        tcr_coords = None
        if r["complex_type"] == "TCR_PMHC1" and len(tcr_chs) >= 1:
            tc_list = [
                a.coord for tch in tcr_chs for res in tch if res.id[0] == " "
                for a in res.get_atoms() if a.element != "H"
            ]
            if len(tc_list) > 50:
                tcr_coords = np.array(tc_list, dtype=np.float32)

        has_any_tcr_contact = False
        tmp_tcr_res = []
        for pos0, (rc, rf, orig_res) in enumerate(zip(pep_copy_res, pep_free_res, pep_res)):
            pos1 = pos0 + 1
            aa = pep[pos0]
            sasa_pmhc = float(rc.sasa)
            sasa_free = max(float(rf.sasa), MAX_AA_SASA.get(aa, 180.0) * 0.5)
            frac_exp = float(np.clip(sasa_pmhc / MAX_AA_SASA.get(aa, 200.0), 0.0, 1.0))
            frac_vs_free = float(np.clip(sasa_pmhc / max(1.0, float(rf.sasa)), 0.0, 1.0))
            if pos1 in (2, L):
                zone = "Primary_Anchor_P2_POmega"
            elif pos1 in (1, 3):
                zone = "Auxiliary_N_P1_P3"
            else:
                zone = "Central_TCR_Bulge_P4_POmegaMinus1"

            sasa_rows.append({
                "pdb_id": pid,
                "complex_type": r["complex_type"],
                "resolution": r["resolution"],
                "mhc_allele": r["mhc_allele"],
                "groove_34seq": r["groove_34seq"],
                "peptide": pep,
                "length": L,
                "pos_1based": pos1,
                "aa": aa,
                "pos_zone": zone,
                "sasa_pmhc_A2": round(sasa_pmhc, 2),
                "sasa_free_pep_A2": round(float(rf.sasa), 2),
                "frac_exposed_pmhc": round(frac_exp, 4),
                "frac_exposed_vs_free": round(frac_vs_free, 4),
            })

            if tcr_coords is not None:
                ra = np.array([a.coord for a in orig_res.get_atoms() if a.element != "H"], dtype=np.float32)
                # Sidechain-only contacts (excluding backbone N, CA, C, O, unless Gly)
                sc_a = np.array(
                    [a.coord for a in orig_res.get_atoms() if a.element != "H" and (aa == "G" or a.name not in ("N", "CA", "C", "O"))],
                    dtype=np.float32,
                )
                dists = np.linalg.norm(tcr_coords[:, None, :] - ra[None, :, :], axis=-1)
                min_d = float(dists.min())
                n_contacts_45 = int((dists <= 4.5).sum())
                sc_min_d = float(np.linalg.norm(tcr_coords[:, None, :] - sc_a[None, :, :], axis=-1).min()) if len(sc_a) > 0 else min_d
                if min_d <= 4.5:
                    has_any_tcr_contact = True
                tmp_tcr_res.append({
                    "pdb_id": pid,
                    "resolution": r["resolution"],
                    "mhc_allele": r["mhc_allele"],
                    "peptide": pep,
                    "length": L,
                    "pos_1based": pos1,
                    "aa": aa,
                    "pos_zone": zone,
                    "sasa_pmhc_A2": round(sasa_pmhc, 2),
                    "frac_exposed_pmhc": round(frac_exp, 4),
                    "min_tcr_heavy_dist_A": round(min_d, 3),
                    "min_tcr_sidechain_dist_A": round(sc_min_d, 3),
                    "is_tcr_contact_4p5A": int(min_d <= 4.5),
                    "is_tcr_sidechain_contact_4p5A": int(sc_min_d <= 4.5),
                    "n_tcr_atom_contacts_4p5A": n_contacts_45,
                })

        if has_any_tcr_contact:
            tcr_rows.extend(tmp_tcr_res)

    return pd.DataFrame(sasa_rows), pd.DataFrame(tcr_rows)


def main() -> None:
    t0 = time.time()
    df_c = pd.read_csv(DATA_DIR / "hla_groove_34residue_sequences.csv")
    g_map = {norm_hla(k): str(v).strip()[:34] for k, v in zip(df_c["HLA"], df_c["HLA_sequence"])}

    entries = fetch_all_b2m_metadata()
    df_sel = curate_pmhc_and_tcr_entries(entries, g_map)
    ensure_cif_downloaded(df_sel["pdb_id"].unique().tolist())

    df_sasa, df_tcr = compute_sasa_and_tcr_contacts(df_sel)

    # Deduplicate SASA table to 1 crystal per unique (mhc_allele, peptide) preferring FREE_PMHC1 then best resolution
    df_sasa["is_free_prio"] = (df_sasa["complex_type"] == "FREE_PMHC1").astype(int)
    best_pdb_per_mp = (
        df_sasa[["pdb_id", "mhc_allele", "peptide", "is_free_prio", "resolution"]]
        .drop_duplicates()
        .sort_values(["is_free_prio", "resolution"], ascending=[False, True])
        .drop_duplicates(subset=["mhc_allele", "peptide"])
    )
    keep_pdbs = set(best_pdb_per_mp["pdb_id"])
    df_sasa_nr = df_sasa[df_sasa["pdb_id"].isin(keep_pdbs)].drop(columns=["is_free_prio"]).reset_index(drop=True)

    p_sasa = DATA_DIR / "R1_expanded_pmhc1_crystal_sasa_residues.csv"
    df_sasa_nr.to_csv(p_sasa, index=False)

    p_tcr = DATA_DIR / "R1_tcr_pmhc1_crystal_cdr_contacts.csv"
    df_tcr.to_csv(p_tcr, index=False)

    # Extract exact Same-Peptide / Different-Allele crystal pairs!
    pep_al_cnt = df_sasa_nr.groupby("peptide")["mhc_allele"].nunique()
    same_pep_multi_al = sorted(pep_al_cnt[pep_al_cnt >= 2].index.tolist())
    df_multi_al = df_sasa_nr[df_sasa_nr["peptide"].isin(same_pep_multi_al)].copy().reset_index(drop=True)
    df_multi_al.to_csv(DATA_DIR / "R1_same_peptide_diff_allele_crystals.csv", index=False)

    # Summarize independent PDB TCR-pMHC Contact Prior:
    # 1) Position contact probability given length L: P(contact <= 4.5A | L, pos_1based)
    pos_prior = {}
    for (L, pos1), grp in df_tcr.groupby(["length", "pos_1based"]):
        pos_prior[f"L{int(L)}_P{int(pos1)}"] = {
            "n_crystals": int(len(grp)),
            "contact_freq_4p5A": round(float(grp["is_tcr_contact_4p5A"].mean()), 4),
            "sidechain_contact_freq_4p5A": round(float(grp["is_tcr_sidechain_contact_4p5A"].mean()), 4),
            "mean_atom_contacts": round(float(grp["n_tcr_atom_contacts_4p5A"].mean()), 3),
            "mean_frac_exposed_pmhc": round(float(grp["frac_exposed_pmhc"].mean()), 4),
        }

    # 2) Per-AA outward bulge contact statistics in solved TCR-pMHC crystals (P4..P_{Omega-1})
    bulge_tcr = df_tcr[df_tcr["pos_zone"] == "Central_TCR_Bulge_P4_POmegaMinus1"]
    aa_prior = {}
    for aa in sorted(VALID_AAS):
        sub = bulge_tcr[bulge_tcr["aa"] == aa]
        sub_exp = sub[sub["frac_exposed_pmhc"] >= 0.20]
        aa_prior[aa] = {
            "n_bulge_residues": int(len(sub)),
            "n_exposed_bulge": int(len(sub_exp)),
            "contact_freq_all_bulge": round(float(sub["is_tcr_contact_4p5A"].mean()), 4) if len(sub) else 0.0,
            "sidechain_contact_freq_exposed": round(float(sub_exp["is_tcr_sidechain_contact_4p5A"].mean()), 4) if len(sub_exp) else 0.0,
            "mean_atom_contacts_exposed": round(float(sub_exp["n_tcr_atom_contacts_4p5A"].mean()), 3) if len(sub_exp) else 0.0,
            "mean_frac_exposed_bulge": round(float(sub["frac_exposed_pmhc"].mean()), 4) if len(sub) else 0.0,
        }

    summary = {
        "n_nonredundant_pmhc1_crystals": int(df_sasa_nr["pdb_id"].nunique()),
        "n_pmhc1_residues": int(len(df_sasa_nr)),
        "n_unique_hla_alleles_in_crystals": int(df_sasa_nr["mhc_allele"].nunique()),
        "n_free_pmhc1_crystals": int(df_sasa_nr[df_sasa_nr["complex_type"] == "FREE_PMHC1"]["pdb_id"].nunique()),
        "n_tcr_pmhc1_ternary_crystals": int(df_tcr["pdb_id"].nunique()),
        "n_tcr_pmhc1_residues": int(len(df_tcr)),
        "same_peptide_diff_allele_peptides": same_pep_multi_al,
        "position_contact_prior": pos_prior,
        "amino_acid_bulge_tcr_contact_stats": aa_prior,
    }
    (RESULTS_DIR / "R1_pdb_tcr_contact_prior_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n=== [DONE STEP 2 in {time.time()-t0:.1f}s] ===\n"
        f"  Non-redundant pMHC-I crystals: {summary['n_nonredundant_pmhc1_crystals']} ({summary['n_pmhc1_residues']} residues across {summary['n_unique_hla_alleles_in_crystals']} alleles)\n"
        f"  Solved TCR-pMHC-I ternary crystals: {summary['n_tcr_pmhc1_ternary_crystals']} ({summary['n_tcr_pmhc1_residues']} residues)\n"
        f"  Same-peptide / multi-allele crystal sets: {len(same_pep_multi_al)} -> {same_pep_multi_al[:12]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
