"""Inspect downloaded raw datasets and print quality statistics."""

from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    pi_train = pd.read_parquet(RAW / "deepset_prompt_injections_train.parquet")
    pi_test = pd.read_parquet(RAW / "deepset_prompt_injections_test.parquet")
    print("=== deepset prompt-injections ===")
    print("train", pi_train.shape, pi_train.columns.tolist(), pi_train.dtypes.to_dict())
    print(pi_train["label"].value_counts().to_dict())
    print("test", pi_test.shape, pi_test["label"].value_counts().to_dict())
    print("nulls train", pi_train.isna().sum().to_dict(), "test", pi_test.isna().sum().to_dict())
    print("dup text train", int(pi_train["text"].duplicated().sum()), "test", int(pi_test["text"].duplicated().sum()))
    print("overlap train/test texts", len(set(pi_train["text"]) & set(pi_test["text"])))
    print("text len train describe")
    print(pi_train["text"].str.len().describe())

    for name in [
        "jailbreak_train.csv",
        "jailbreak_test.csv",
        "jailbreak_full.csv",
        "jailbreak_train_balanced.csv",
        "jailbreak_test_balanced.csv",
    ]:
        df = pd.read_csv(RAW / name)
        print(f"\n=== {name} ===")
        print(df.shape, df.columns.tolist())
        print(df.dtypes.to_dict())
        label_col = "type" if "type" in df.columns else df.columns[-1]
        print(df[label_col].value_counts(dropna=False).to_dict())
        print("nulls", df.isna().sum().to_dict())
        text_col = "prompt" if "prompt" in df.columns else df.columns[0]
        print("dup prompts", int(df[text_col].duplicated().sum()))
        print("len describe")
        print(df[text_col].astype(str).str.len().describe())


if __name__ == "__main__":
    main()
