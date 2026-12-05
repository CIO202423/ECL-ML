"""Run the documented experiment scripts; --list never starts training."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "v1": ["data_preprocessing.py", "data_analysis.py", "training.py"],
    "v2": ["training_v2.py"],
    "real": ["training_real.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"])
    parser.add_argument("--list", action="store_true", help="Only list commands")
    args = parser.parse_args()
    if args.list:
        for name, scripts in EXPERIMENTS.items():
            print(f"{name}: " + " -> ".join(f"python {s}" for s in scripts))
        return
    if args.experiment is None:
        parser.error("choose --experiment v1|v2|real|all, or use --list")
    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for name in names:
        for script in EXPERIMENTS[name]:
            print(f"[{name}] {sys.executable} {script}", flush=True)
            subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
