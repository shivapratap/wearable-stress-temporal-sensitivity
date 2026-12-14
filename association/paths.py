"""Resolve inputs relative to this repository and a caller-supplied run."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AUDIT = "study2a_protocol_time_audit"
REFERENCE = HERE / "reference"
SIM = (REPO / "workflow" / AUDIT / "reports/publication_20261022/"
       "minimal_simulation_20261022/run_minimal_simulation.py")


def audit_work(study_run):
    path = study_run.resolve() / "work" / AUDIT
    if not path.is_dir():
        raise FileNotFoundError(f"Expected a run from run_study.py with analysis outputs in {path}")
    return path


def add_window_arguments(parser):
    parser.add_argument("--study-run", type=Path, required=True, help="Output directory of run_study.py")
    parser.add_argument("--wesad", type=Path, required=True, help="WESAD root containing S*/S*_quest.csv")
