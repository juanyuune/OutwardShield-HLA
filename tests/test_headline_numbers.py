"""Headline numbers recomputed from the shipped tables (needs numpy, pandas, scikit-learn; no raw data)."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _log():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "utils" / "verify_headline_numbers.py")],
                         capture_output=True, text=True, check=True)
    return out.stdout


def test_counts_and_split_integrity():
    log = _log()
    assert "rows all/binders/canonical: 10879 6176 4858" in log
    assert "DEV/FROZEN: 5407 769" in log
    assert "PMID overlap: 0" in log
    assert "8-mer overlap: 0" in log
    assert "studies spanning >1 fold: 0" in log


def test_within_study_tier_and_auroc():
    log = _log()
    assert "Tier n>=20,>=5/class: K=29 n=2188" in log
    assert re.search(r"mhcflurry_presentation +pooled 0\.644 +within-study n-weighted 0\.673", log)
    assert re.search(r"foreignness_b62 +pooled 0\.624 +within-study n-weighted 0\.502", log)
