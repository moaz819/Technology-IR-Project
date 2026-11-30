"""Entry point for the Technology Information Retrieval project."""

import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
SRC_DIR = PROJECT_DIR / "src"

SCRIPTS = [
    "dataset_processing.py",
    "positional_index.py",
    "validate_index.py",
    "tf_df_idf.py",
    "weighting.py",
    "queries.py",
    "similarity_ranking.py",
]


def main():
    python_executable = sys.executable

    for script in SCRIPTS:
        script_path = SRC_DIR / script

        print(f"\n{'=' * 60}")
        print(f"Running: {script}")
        print("=" * 60)

        result = subprocess.run(
            [python_executable, str(script_path)],
            cwd=PROJECT_DIR
        )

        if result.returncode != 0:
            print(f"\nPipeline stopped: {script} failed.")
            sys.exit(result.returncode)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()