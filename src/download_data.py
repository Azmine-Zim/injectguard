"""Download the public prompt-security datasets used by this project."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FILES = {
    "deepset_prompt_injections_train.parquet": "https://huggingface.co/datasets/deepset/prompt-injections/resolve/main/data/train-00000-of-00001-9564e8b05b4757ab.parquet",
    "deepset_prompt_injections_test.parquet": "https://huggingface.co/datasets/deepset/prompt-injections/resolve/main/data/test-00000-of-00001-701d16158af87368.parquet",
    "jailbreak_full.csv": "https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/main/default/jailbreak_dataset_full.csv",
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = RAW / name
        print(f"Downloading {name}")
        urlretrieve(url, dest)
        print(f"Saved {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
