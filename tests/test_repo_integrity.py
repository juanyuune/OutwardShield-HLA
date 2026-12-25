"""Structure checks that need no data processing."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_SHA256 = "e4c45f98c165d5285b7efff24d9ee2af5bf83af8a0b9ecc28ed928b17d2e9f1f"


def test_expected_folders():
    for d in ("data", "results", "figures", "scripts", "docs", "tests"):
        assert (ROOT / d).is_dir(), d


def test_stage_a_weights_checksum():
    p = ROOT / "scripts" / "weights" / "stageA_outward_exposure_locked.pt"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == WEIGHTS_SHA256


def test_every_data_table_is_documented():
    text = (ROOT / "data" / "DATA_DICTIONARY.md").read_text(encoding="utf8")
    missing = [p.name for p in (ROOT / "data").glob("*.csv") if p.name not in text]
    assert not missing, missing


def test_no_manuscript_files():
    banned = {".tex", ".docx", ".bib", ".aux"}
    found = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
             if p.is_file() and ".git" not in p.parts and p.suffix.lower() in banned]
    assert not found, found
