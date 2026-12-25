"""Clean public prompt-security datasets and freeze stratified splits."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SEED = 42
NEAR_DUP_THRESHOLD = 0.95


def _normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.replace("\u00a0", " ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def canonicalize(text: str) -> str:
    """Normalize superficial markup so template copies can be detected."""
    text = str(text).replace("\u00a0", " ")
    text = text.replace("```", " ")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def drop_near_duplicates(df: pd.DataFrame, threshold: float = NEAR_DUP_THRESHOLD) -> pd.DataFrame:
    """Keep one representative from each same-label near-duplicate cluster."""
    work = df.copy().reset_index(drop=True)
    work["canon"] = work["text"].map(canonicalize)
    work = work[work["canon"].str.len() > 0].copy()
    work["text_len"] = work["text"].str.len()
    work = (
        work.sort_values(["canon", "text_len"], ascending=[True, False])
        .drop_duplicates(subset=["canon"], keep="first")
        .reset_index(drop=True)
    )
    if len(work) <= 1:
        return work.drop(columns=["canon", "text_len"])

    vec = TfidfVectorizer(min_df=1, ngram_range=(1, 2), max_features=30000)
    matrix = vec.fit_transform(work["canon"])
    sims = cosine_similarity(matrix)
    parent = list(range(len(work)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    labels = work["label_name"].tolist()
    for i in range(len(work)):
        for j in range(i + 1, len(work)):
            if labels[i] == labels[j] and sims[i, j] >= threshold:
                union(i, j)

    keep_idx = []
    best_for_root: dict[int, int] = {}
    for i in range(len(work)):
        root = find(i)
        prev = best_for_root.get(root)
        if prev is None or work.iloc[i]["text_len"] > work.iloc[prev]["text_len"]:
            best_for_root[root] = i
    keep_idx = sorted(best_for_root.values())
    return work.iloc[keep_idx].drop(columns=["canon", "text_len"]).reset_index(drop=True)


def load_prompt_injection() -> pd.DataFrame:
    train = pd.read_parquet(RAW / "deepset_prompt_injections_train.parquet")
    test = pd.read_parquet(RAW / "deepset_prompt_injections_test.parquet")
    df = pd.concat([train, test], ignore_index=True)
    df["text"] = _normalize_text(df["text"])
    df = df[df["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["label_name"] = df["label"].map({0: "benign", 1: "injection"})
    df["binary_label"] = df["label"].astype(int)
    df["source"] = "deepset_prompt_injections"
    df["task"] = "prompt_injection"
    df = drop_near_duplicates(df)
    return df[["text", "label", "label_name", "binary_label", "source", "task"]]


def load_jailbreak() -> pd.DataFrame:
    df = pd.read_csv(RAW / "jailbreak_full.csv")
    df["text"] = _normalize_text(df["prompt"])
    df = df[df["text"].str.len() > 0].copy()
    # Drop exact duplicate prompts. If a prompt appears with conflicting labels, drop all copies.
    label_nunique = df.groupby("text")["type"].nunique()
    conflicted = set(label_nunique[label_nunique > 1].index)
    df = df[~df["text"].isin(conflicted)].drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["label_name"] = df["type"].str.lower().str.strip()
    df["label"] = df["label_name"].map({"benign": 0, "jailbreak": 1})
    df["binary_label"] = df["label"].astype(int)
    df["source"] = "jackhhao_jailbreak_classification"
    df["task"] = "jailbreak"
    df = drop_near_duplicates(df)
    return df[["text", "label", "label_name", "binary_label", "source", "task"]]


def stratified_split(df: pd.DataFrame, label_col: str = "label") -> dict[str, pd.DataFrame]:
    train_val, test = train_test_split(
        df, test_size=0.15, random_state=SEED, stratify=df[label_col]
    )
    train, val = train_test_split(
        train_val, test_size=0.1764705882, random_state=SEED, stratify=train_val[label_col]
    )
    # 0.85 * 0.17647 ~= 0.15, so train/val/test ~= 70/15/15
    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def summarize(df: pd.DataFrame) -> dict:
    lengths = df["text"].str.len()
    tokens = df["text"].str.split().str.len()
    return {
        "n": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label_name"].value_counts().to_dict().items()},
        "char_len": {
            "mean": float(lengths.mean()),
            "std": float(lengths.std()),
            "min": int(lengths.min()),
            "median": float(lengths.median()),
            "max": int(lengths.max()),
        },
        "token_len": {
            "mean": float(tokens.mean()),
            "std": float(tokens.std()),
            "min": int(tokens.min()),
            "median": float(tokens.median()),
            "max": int(tokens.max()),
        },
    }


def save_split(name: str, splits: dict[str, pd.DataFrame]) -> None:
    out_dir = PROCESSED / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, frame in splits.items():
        frame.to_csv(out_dir / f"{split_name}.csv", index=False, encoding="utf-8")
        frame.to_parquet(out_dir / f"{split_name}.parquet", index=False)


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)

    pi = load_prompt_injection()
    jb = load_jailbreak()

    overlap = set(pi["text"]) & set(jb["text"])
    pi_splits = stratified_split(pi)
    jb_splits = stratified_split(jb)

    combined = pd.concat(
        [
            pi.assign(label_name=pi["label_name"], multiclass=pi["label_name"]),
            jb.assign(label_name=jb["label_name"], multiclass=jb["label_name"]),
        ],
        ignore_index=True,
    )
    # Combined binary task: benign vs any malicious prompt.
    combined["binary_label"] = (combined["label_name"] != "benign").astype(int)
    combined["label"] = combined["binary_label"]
    combined_bin_splits = stratified_split(combined, label_col="binary_label")

    # Combined three-class task.
    class_to_id = {"benign": 0, "injection": 1, "jailbreak": 2}
    combined3 = combined.copy()
    combined3["label"] = combined3["label_name"].map(class_to_id).astype(int)
    combined3_splits = stratified_split(combined3, label_col="label")

    save_split("prompt_injection", pi_splits)
    save_split("jailbreak", jb_splits)
    save_split("combined_binary", combined_bin_splits)
    save_split("combined_multiclass", combined3_splits)

    pi.to_csv(PROCESSED / "prompt_injection_full.csv", index=False, encoding="utf-8")
    jb.to_csv(PROCESSED / "jailbreak_full.csv", index=False, encoding="utf-8")
    combined3.to_csv(PROCESSED / "combined_full.csv", index=False, encoding="utf-8")

    stats = {
        "seed": SEED,
        "prompt_injection": summarize(pi),
        "jailbreak": summarize(jb),
        "combined": {
            "n": int(len(combined3)),
            "label_counts": {
                str(k): int(v) for k, v in combined3["label_name"].value_counts().to_dict().items()
            },
        },
        "near_dup_threshold": NEAR_DUP_THRESHOLD,
        "text_overlap_between_corpora": int(len(overlap)),
        "splits": {
            "prompt_injection": {k: int(len(v)) for k, v in pi_splits.items()},
            "jailbreak": {k: int(len(v)) for k, v in jb_splits.items()},
            "combined_binary": {k: int(len(v)) for k, v in combined_bin_splits.items()},
            "combined_multiclass": {k: int(len(v)) for k, v in combined3_splits.items()},
        },
        "split_label_counts": {
            "prompt_injection": {
                split: frame["label_name"].value_counts().to_dict() for split, frame in pi_splits.items()
            },
            "jailbreak": {
                split: frame["label_name"].value_counts().to_dict() for split, frame in jb_splits.items()
            },
            "combined_multiclass": {
                split: frame["label_name"].value_counts().to_dict()
                for split, frame in combined3_splits.items()
            },
        },
    }
    (PROCESSED / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
