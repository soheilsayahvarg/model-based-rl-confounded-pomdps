"""Run the preprint's verification scripts against the committed results."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DRIVERS = ROOT / "Extension" / "poc"
CHECKS = (
    "run_submission_checks.py",
    "verify_workshop_numbers.py",
    "verify_strengthening.py",
    "verify_v2_tables.py",
)
SENSITIVITY_DRIVERS = ("run_external_validity.py", "run_reward_reversal.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-ist", action="store_true",
        help="Also verify IST results after running Extension/poc/fetch_ist.py.",
    )
    args = parser.parse_args()
    checks = (*CHECKS, "verify_ist_experiment.py") if args.with_ist else CHECKS
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")

    for script in (*checks, *SENSITIVITY_DRIVERS):
        print(f"\n{script}", flush=True)
        child_env = {**env, "VERIFY_ONLY": "1"} if script in SENSITIVITY_DRIVERS else env
        result = subprocess.run([sys.executable, str(DRIVERS / script)], cwd=ROOT, env=child_env)
        if result.returncode:
            return result.returncode

    print("\nRecreating Figure 1", flush=True)
    figure = ROOT / "Extension" / "paper" / "gains.pdf"
    if not figure.is_file():
        raise FileNotFoundError(figure)
    with TemporaryDirectory() as directory:
        output = Path(directory) / figure.name
        result = subprocess.run(
            [sys.executable, str(DRIVERS / "plot_gains.py"), "--out", str(output)],
            cwd=ROOT, env={**env, "MPLBACKEND": "Agg"},
        )
        return result.returncode


if __name__ == "__main__":
    sys.exit(main())
