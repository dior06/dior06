"""Recompute both backtests before checking their daily returns and trades."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for step in ("research", "walkforward", "inference", "diagnostics", "run_tests"):
        subprocess.run([sys.executable, f"{step}.py"], cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()
