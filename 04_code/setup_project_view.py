"""Build a disposable working copy OutShield/_project/ in the layout the original scripts expect:
   _project/data  results(flat)  figures  final  code_and_weights(+checkpoints)  external/
Curated folders are never written to by the scripts; delete _project/ any time and rerun this.
Usage: python 04_code/setup_project_view.py [--force]"""
import shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; P = R / "_project"
if P.exists() and "--force" not in sys.argv:
    sys.exit(f"{P} exists; use --force to rebuild")
shutil.rmtree(P, ignore_errors=True)
(P / "results").mkdir(parents=True); (P / "external" / "scratch").mkdir(parents=True)
shutil.copytree(R / "02_data", P / "data")
for f in (R / "03_results").rglob("*"):
    if f.is_file(): shutil.copy2(f, P / "results" / f.name)
shutil.copytree(R / "01_figures", P / "figures")
(P / "final").mkdir(parents=True, exist_ok=True)  # build folder for tables written by the table scripts
(P / "code_and_weights" / "checkpoints").mkdir(parents=True)
for f in (R / "04_code" / "pipeline").glob("*.py"): shutil.copy2(f, P / "code_and_weights" / f.name)
shutil.copy2(R / "04_code" / "weights" / "stageA_outward_exposure_locked.pt",
             P / "code_and_weights" / "checkpoints" / "r1_outwardshield_interpretable_locked.pt")
print("ready:", P)
print("External raw inputs (NOT shipped) go in", P / "external", "- see 04_code/pipeline/RUN_ORDER.md")
