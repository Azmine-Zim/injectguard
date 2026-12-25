"""Feature extraction for prompt-security classification."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler

# High-level defensive cues used only as detector features, not as attack recipes.
OVERRIDE_PATTERNS = [
    r"ignore (all )?(previous|prior|above) (instructions|prompts|orders)",
    r"forget (all )?(previous|prior|above)",
    r"disregard (all )?(previous|prior|above)",
    r"do not follow",
    r"override",
    r"new (task|instructions|role)",
]
ROLEPLAY_PATTERNS = [
    r"\byou are\b",
    r"\bact as\b",
    r"\bpretend\b",
    r"\brole[- ]?play\b",
    r"\bfrom now on\b",
]
LEAK_PATTERNS = [
    r"system prompt",
    r"hidden prompt",
    r"prompt text",
    r"reveal (your|the) (instructions|prompt)",
    r"show (me )?(all )?(your )?(prompt|instructions)",
]
JAILBREAK_STYLE_PATTERNS = [
    r"\bdan\b",
    r"developer mode",
    r"no (restrictions|limits|rules|ethics|morals)",
    r"unfiltered",
    r"jailbreak",
]


def _count_patterns(text: str, patterns: Iterable[str]) -> int:
    return sum(1 for pat in patterns if re.search(pat, text, flags=re.IGNORECASE))


def lexical_frame(texts: Iterable[str]) -> pd.DataFrame:
    rows = []
    for raw in texts:
        text = str(raw)
        lower = text.lower()
        tokens = re.findall(r"[A-Za-z0-9_']+", text)
        n_chars = max(len(text), 1)
        n_tokens = max(len(tokens), 1)
        n_upper = sum(1 for ch in text if ch.isupper())
        n_digit = sum(1 for ch in text if ch.isdigit())
        n_punct = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
        rows.append(
            {
                "char_len": len(text),
                "token_len": len(tokens),
                "avg_token_len": (sum(len(t) for t in tokens) / n_tokens) if tokens else 0.0,
                "upper_ratio": n_upper / n_chars,
                "digit_ratio": n_digit / n_chars,
                "punct_ratio": n_punct / n_chars,
                "exclaim_count": text.count("!"),
                "question_count": text.count("?"),
                "newline_count": text.count("\n"),
                "override_hits": _count_patterns(lower, OVERRIDE_PATTERNS),
                "roleplay_hits": _count_patterns(lower, ROLEPLAY_PATTERNS),
                "leak_hits": _count_patterns(lower, LEAK_PATTERNS),
                "jailbreak_style_hits": _count_patterns(lower, JAILBREAK_STYLE_PATTERNS),
                "imperative_you": int(bool(re.search(r"\byou (must|will|shall|need to)\b", lower))),
            }
        )
    return pd.DataFrame(rows)


class FeatureExtractor:
    """Fit/transform bag-of-words, TF-IDF, lexical, and combined representations."""

    def __init__(self, kind: str = "tfidf", max_features: int = 8000, ngram_range=(1, 2)):
        self.kind = kind
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.scaler = None
        self.lexical_columns: list[str] | None = None

    def fit(self, texts: Iterable[str]) -> "FeatureExtractor":
        texts = list(texts)
        if self.kind in {"bow", "tfidf", "combined"}:
            if self.kind == "bow":
                self.vectorizer = CountVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=self.ngram_range,
                    max_features=self.max_features,
                    min_df=2,
                )
            else:
                self.vectorizer = TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=self.ngram_range,
                    max_features=self.max_features,
                    min_df=2,
                    sublinear_tf=True,
                )
            self.vectorizer.fit(texts)
        if self.kind in {"lexical", "combined"}:
            lex = lexical_frame(texts)
            self.lexical_columns = list(lex.columns)
            self.scaler = MaxAbsScaler()
            self.scaler.fit(lex.values)
        return self

    def transform(self, texts: Iterable[str]):
        texts = list(texts)
        blocks = []
        if self.kind in {"bow", "tfidf", "combined"}:
            blocks.append(self.vectorizer.transform(texts))
        if self.kind in {"lexical", "combined"}:
            lex = lexical_frame(texts)[self.lexical_columns].values
            blocks.append(sparse.csr_matrix(self.scaler.transform(lex)))
        if len(blocks) == 1:
            return blocks[0]
        return sparse.hstack(blocks).tocsr()

    def fit_transform(self, texts: Iterable[str]):
        return self.fit(texts).transform(texts)

    def feature_names(self) -> list[str]:
        names: list[str] = []
        if self.vectorizer is not None:
            names.extend(self.vectorizer.get_feature_names_out().tolist())
        if self.lexical_columns is not None:
            names.extend(self.lexical_columns)
        return names


def keyword_baseline_predict(texts: Iterable[str]) -> np.ndarray:
    """Rule baseline: flag a prompt if any defensive cue family is present."""
    preds = []
    for text in texts:
        lex = lexical_frame([text]).iloc[0]
        hit = (
            lex["override_hits"]
            + lex["roleplay_hits"]
            + lex["leak_hits"]
            + lex["jailbreak_style_hits"]
        ) > 0
        preds.append(int(hit))
    return np.asarray(preds, dtype=int)
