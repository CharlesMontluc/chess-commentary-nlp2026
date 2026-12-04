"""Download the raw dataset from Hugging Face into data/raw/.

Writes one CSV per official split (chess_train.csv, chess_test.csv), which are the
exact files the preprocessing pipeline expects. The official split is NOT used for
modelling (it leaks games between train and test); src/preprocessing.py merges both
files and re-splits by game_id.

Usage:
    python data/scripts/download_data.py                # writes to data/raw
    python data/scripts/download_data.py --out-dir /tmp/x
"""

import argparse
from pathlib import Path

import yaml
from datasets import load_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]


def download(hf_name: str, out_dir: Path) -> list[Path]:
    """Download every split of `hf_name` and save each one as chess_<split>.csv.

    Args:
        hf_name: Hugging Face dataset id, e.g. "pilipolio/chess-positions-concepts".
        out_dir: Folder where the CSV files are written (created if missing).

    Returns:
        The paths of the written CSV files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(hf_name)
    written = []
    for split_name, split in dataset.items():
        path = out_dir / f"chess_{split_name}.csv"
        split.to_pandas().to_csv(path, index=False)
        print(f"{split_name}: {len(split):,} rows -> {path}")
        written.append(path)
    return written


def main() -> None:
    """Parse command-line arguments and run the download."""
    config = yaml.safe_load((REPO_ROOT / "configs" / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / config["paths"]["raw_dir"])
    args = parser.parse_args()
    download(config["dataset"]["hf_name"], args.out_dir)


if __name__ == "__main__":
    main()
