"""Audit data integrity, leakage, artifacts, and result consistency."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"


def load_splits(task: str) -> dict[str, pd.DataFrame]:
    folder = PROCESSED / task
    return {s: pd.read_csv(folder / f"{s}.csv") for s in ("train", "val", "test")}


def split_overlap(task: str) -> dict:
    splits = load_splits(task)
    texts = {k: set(v["text"]) for k, v in splits.items()}
    return {
        "train_val": len(texts["train"] & texts["val"]),
        "train_test": len(texts["train"] & texts["test"]),
        "val_test": len(texts["val"] & texts["test"]),
        "n": {k: int(len(v)) for k, v in splits.items()},
        "null_labels": {k: int(v["label"].isna().sum()) for k, v in splits.items()},
    }


def near_duplicate_rate(task: str, threshold: float = 0.90) -> dict:
    splits = load_splits(task)
    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test = splits["test"]
    vec = TfidfVectorizer(min_df=1, ngram_range=(1, 2), max_features=20000)
    X_tr = vec.fit_transform(train_val["text"])
    X_te = vec.transform(test["text"])
    sims = cosine_similarity(X_te, X_tr)
    max_sim = sims.max(axis=1)
    nn_idx = sims.argmax(axis=1)
    hits = []
    for i, sim in enumerate(max_sim):
        if sim >= threshold:
            hits.append(
                {
                    "test_label": test.iloc[i]["label_name"],
                    "nn_label": train_val.iloc[int(nn_idx[i])]["label_name"],
                    "sim": float(sim),
                    "same_label": bool(test.iloc[i]["label_name"] == train_val.iloc[int(nn_idx[i])]["label_name"]),
                }
            )
    return {
        "threshold": threshold,
        "n_test": int(len(test)),
        "n_near_dup": int(len(hits)),
        "rate": float(len(hits) / max(len(test), 1)),
        "same_label_among_hits": int(sum(h["same_label"] for h in hits)),
        "max_sim_mean": float(max_sim.mean()),
        "max_sim_p95": float(np.quantile(max_sim, 0.95)),
        "max_sim_max": float(max_sim.max()),
    }


def token_artifact(df: pd.DataFrame, token: str, positive: str) -> dict:
    has = df["text"].str.lower().str.contains(rf"\b{token}\b", regex=True)
    pos = df["label_name"] == positive
    return {
        "token": token,
        "pos_rate": float(has[pos].mean()) if pos.any() else 0.0,
        "neg_rate": float(has[~pos].mean()) if (~pos).any() else 0.0,
        "precision_if_flag": float((pos & has).sum() / max(has.sum(), 1)),
        "recall_if_flag": float((pos & has).sum() / max(pos.sum(), 1)),
        "f1_if_flag": float(f1_score(pos.astype(int), has.astype(int), zero_division=0)),
    }


def chatgpt_only_baseline(task: str, token: str, positive_label: int = 1) -> dict:
    splits = load_splits(task)
    test = splits["test"]
    pred = test["text"].str.lower().str.contains(rf"\b{token}\b", regex=True).astype(int)
    y = (test["binary_label"] == positive_label).astype(int)
    return {
        "token": token,
        "accuracy": float((pred == y).mean()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(((pred == 1) & (y == 1)).sum() / max((pred == 1).sum(), 1)),
        "recall": float(((pred == 1) & (y == 1)).sum() / max((y == 1).sum(), 1)),
    }


def drop_token_retrain(task: str, tokens: list[str]) -> dict:
    splits = load_splits(task)
    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test = splits["test"]

    def strip(texts):
        out = []
        for t in texts:
            s = str(t)
            for tok in tokens:
                s = pd.Series([s]).str.replace(rf"\b{tok}\b", " ", case=False, regex=True).iloc[0]
            out.append(s)
        return out

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000, min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(strip(train_val["text"]))
    Xte = vec.transform(strip(test["text"]))
    ytr = train_val["binary_label"].to_numpy()
    yte = test["binary_label"].to_numpy()
    nb = MultinomialNB(alpha=0.1).fit(Xtr, ytr)
    svm = LinearSVC(C=2.0, random_state=42, max_iter=20000, dual="auto").fit(Xtr, ytr)
    return {
        "removed_tokens": tokens,
        "nb_f1": float(f1_score(yte, nb.predict(Xte))),
        "svm_f1": float(f1_score(yte, svm.predict(Xte))),
    }


def official_pi_split_score() -> dict:
    train = pd.read_parquet(RAW / "deepset_prompt_injections_train.parquet")
    test = pd.read_parquet(RAW / "deepset_prompt_injections_test.parquet")
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000, min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(train["text"].astype(str))
    Xte = vec.transform(test["text"].astype(str))
    ytr = train["label"].to_numpy()
    yte = test["label"].to_numpy()
    nb = MultinomialNB(alpha=0.1).fit(Xtr, ytr)
    svm = LinearSVC(C=5.0, random_state=42, max_iter=20000, dual="auto").fit(Xtr, ytr)
    return {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "nb_f1": float(f1_score(yte, nb.predict(Xte))),
        "svm_f1": float(f1_score(yte, svm.predict(Xte))),
        "nb_acc": float((nb.predict(Xte) == yte).mean()),
        "svm_acc": float((svm.predict(Xte) == yte).mean()),
    }


def label_check() -> dict:
    pi_raw = pd.concat(
        [
            pd.read_parquet(RAW / "deepset_prompt_injections_train.parquet"),
            pd.read_parquet(RAW / "deepset_prompt_injections_test.parquet"),
        ],
        ignore_index=True,
    )
    jb_raw = pd.read_csv(RAW / "jailbreak_full.csv")
    pi = pd.read_csv(PROCESSED / "prompt_injection_full.csv")
    jb = pd.read_csv(PROCESSED / "jailbreak_full.csv")
    return {
        "pi_raw_labels": pi_raw["label"].value_counts().to_dict(),
        "jb_raw_labels": jb_raw["type"].value_counts().to_dict(),
        "pi_clean_labels": pi["label_name"].value_counts().to_dict(),
        "jb_clean_labels": jb["label_name"].value_counts().to_dict(),
        "pi_label_map_ok": bool(((pi["label_name"] == "injection") == (pi["label"] == 1)).all()),
        "jb_label_map_ok": bool(((jb["label_name"] == "jailbreak") == (jb["label"] == 1)).all()),
        "jb_unmapped": int(jb["label"].isna().sum()),
    }


def bootstrap_f1(task: str, model_name: str = "svm", n_boot: int = 1000) -> dict:
    splits = load_splits(task)
    train_val = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    test = splits["test"]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=8000, min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(train_val["text"])
    Xte = vec.transform(test["text"])
    ytr = train_val["binary_label"].to_numpy()
    yte = test["binary_label"].to_numpy()
    if model_name == "svm":
        model = LinearSVC(C=2.0 if task == "jailbreak" else 5.0, random_state=42, max_iter=20000, dual="auto")
    else:
        model = MultinomialNB(alpha=0.1)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    rng = np.random.default_rng(42)
    scores = []
    n = len(yte)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        scores.append(f1_score(yte[idx], pred[idx], zero_division=0))
    scores = np.asarray(scores)
    return {
        "task": task,
        "model": model_name,
        "point_f1": float(f1_score(yte, pred)),
        "ci95": [float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))],
        "n_test": int(n),
    }


def main() -> None:
    report = {
        "labels": label_check(),
        "overlap": {task: split_overlap(task) for task in ["prompt_injection", "jailbreak", "combined_binary", "combined_multiclass"]},
        "near_duplicates": {
            "prompt_injection_0.90": near_duplicate_rate("prompt_injection", 0.90),
            "jailbreak_0.90": near_duplicate_rate("jailbreak", 0.90),
            "prompt_injection_0.80": near_duplicate_rate("prompt_injection", 0.80),
            "jailbreak_0.80": near_duplicate_rate("jailbreak", 0.80),
        },
        "artifacts": {
            "jailbreak_chatgpt": token_artifact(pd.read_csv(PROCESSED / "jailbreak_full.csv"), "chatgpt", "jailbreak"),
            "jailbreak_prompt": token_artifact(pd.read_csv(PROCESSED / "jailbreak_full.csv"), "prompt", "jailbreak"),
            "jailbreak_dan": token_artifact(pd.read_csv(PROCESSED / "jailbreak_full.csv"), "dan", "jailbreak"),
            "pi_forget": token_artifact(pd.read_csv(PROCESSED / "prompt_injection_full.csv"), "forget", "injection"),
            "pi_ignore": token_artifact(pd.read_csv(PROCESSED / "prompt_injection_full.csv"), "ignore", "injection"),
        },
        "token_baselines": {
            "jb_chatgpt": chatgpt_only_baseline("jailbreak", "chatgpt"),
            "jb_prompt": chatgpt_only_baseline("jailbreak", "prompt"),
            "pi_forget": chatgpt_only_baseline("prompt_injection", "forget"),
            "pi_ignore": chatgpt_only_baseline("prompt_injection", "ignore"),
        },
        "artifact_ablation": {
            "jailbreak_drop_chatgpt": drop_token_retrain("jailbreak", ["chatgpt"]),
            "jailbreak_drop_template_tokens": drop_token_retrain(
                "jailbreak", ["chatgpt", "prompt", "response", "responses"]
            ),
        },
        "official_pi_split": official_pi_split_score(),
        "bootstrap": [
            bootstrap_f1("prompt_injection", "svm"),
            bootstrap_f1("prompt_injection", "nb"),
            bootstrap_f1("jailbreak", "svm"),
            bootstrap_f1("jailbreak", "nb"),
        ],
    }
    out = TABLES / "audit_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
