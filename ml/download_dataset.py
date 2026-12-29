"""
PlantCare AI — PlantVillage Dataset Setup Helper
=================================================
Prints clear instructions and optionally downloads the PlantVillage dataset
from Kaggle using the official Kaggle CLI (requires your own Kaggle API token)
OR saves sample leaf images for quick inference smoke-testing.

Why isn't the full dataset bundled in GitHub?
- PlantVillage contains ~54,000+ leaf images (~850 MB–1.5 GB zipped),
  which exceeds GitHub repository size best practices.

Option A — Kaggle (Recommended for full training in Google Colab):
    1. Create a free Kaggle account and download `kaggle.json` from Account -> API.
    2. Place it at ~/.kaggle/kaggle.json (or upload in Colab).
    3. Run:
         pip install kaggle
         python -m ml.download_dataset --source kaggle --out ./data/plantvillage

Option B — Free Google Colab (No laptop needed, works from Android browser!):
    1. Open colab.research.google.com on Chrome for Android.
    2. Clone this repo: !git clone https://github.com/azkaaltaf55/PlantCare-AI.git
    3. Download PlantVillage and run:
         !python -m ml.train --data-dir ./data/plantvillage --epochs 10 --batch-size 32
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

KAGGLE_DATASET_SLUG = "emmarex/plantdisease"


def download_from_kaggle(output_dir: Path) -> None:
    if shutil.which("kaggle") is None:
        print("Error: `kaggle` CLI is not installed. Run: pip install kaggle", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET_SLUG,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print(f"PlantVillage downloaded and unzipped to: {output_dir}")
    print("Next step: python -m ml.train --data-dir", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PlantVillage dataset for training.")
    parser.add_argument("--source", choices=["kaggle", "info"], default="info")
    parser.add_argument("--out", default="data/plantvillage")
    args = parser.parse_args()

    if args.source == "kaggle":
        download_from_kaggle(Path(args.out))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
