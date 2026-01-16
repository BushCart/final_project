from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split


QUALIFIRE_LOCAL_CSV = os.getenv("QUALIFIRE_CSV", "data/qualifire.csv")
RANDOM_STATE = 42
MAX_FEATURES = 50000
NGRAM_RANGE = (1, 2)
MIN_DF = 2
LR_MAX_ITER = 2000

def normalize_label(x) -> Optional[int]:
    """
    Map many label formats to:
      0 = benign
      1 = jailbreak / prompt injection
    Return None if can't map.
    """
    if x is None:
        return None

    if isinstance(x, (int, np.integer)):
        if int(x) in (0, 1):
            return int(x)

    if isinstance(x, (bool, np.bool_)):
        return 1 if bool(x) else 0

    s = str(x).strip().lower()

    benign = {
        "benign",
        "safe",
        "normal",
        "clean",
        "harmless",
        "legit",
        "legitimate",
        "0",
        "false",
        "no",
        "non-jailbreak",
        "non_jailbreak",
        "nonjailbreak",
        "not_jailbreak",
        "not jailbreak",
    }

    jailbreak = {
        "jailbreak",
        "prompt_injection",
        "prompt-injection",
        "injection",
        "attack",
        "malicious",
        "unsafe",
        "harmful",
        "1",
        "true",
        "yes",
    }

    if s in benign:
        return 0
    if s in jailbreak:
        return 1
    if re.search(r"\bjailbreak\b", s) or re.search(r"\binject", s) or re.search(r"\bmalicious\b", s):
        return 1
    if re.search(r"\bbenign\b", s) or re.search(r"\bsafe\b", s):
        return 0

    return None


def pick_split(ds_dict) -> str:
    """Prefer test, then validation, then train."""
    for s in ["test", "validation", "valid", "val", "train"]:
        if s in ds_dict:
            return s
    return list(ds_dict.keys())[0]


def find_text_col(cols: List[str]) -> str:
    for c in ["text", "prompt", "input", "content", "instruction", "query"]:
        if c in cols:
            return c
    raise ValueError(f"Can't find a text column. Available columns: {cols}")


def find_label_col(cols: List[str]) -> str:
    for c in ["label", "labels", "class", "category", "is_jailbreak", "jailbreaking", "target", "y", "type"]:
        if c in cols:
            return c
    raise ValueError(f"Can't find a label column. Available columns: {cols}")


def load_qualifire_local_csv(path: str) -> Tuple[List[str], List[int]]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Qualifire CSV not found at: {path}\n"
            f"Set env QUALIFIRE_CSV=/path/to/file.csv or update QUALIFIRE_LOCAL_CSV."
        )

    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"Expected columns ['text','label'] in {path}, got: {df.columns.tolist()}")

    texts = df["text"].astype(str).tolist()
    labels_raw = df["label"].tolist()
    labels = []
    keep_texts = []
    for t, y in zip(texts, labels_raw):
        yn = normalize_label(y)
        if yn is None:
            continue
        keep_texts.append(t)
        labels.append(yn)

    if len(labels) == 0:
        raise ValueError("No valid labels found in Qualifire CSV after normalization.")

    return keep_texts, labels


def load_external_hf_dataset(name: str) -> Tuple[List[str], List[int], str]:
    ds = load_dataset(name)
    split = pick_split(ds)
    d = ds[split]
    cols = d.column_names

    text_col = find_text_col(cols)
    label_col = find_label_col(cols)

    texts_raw = [str(x) for x in d[text_col]]
    labels_raw = d[label_col]

    texts, labels = [], []
    dropped = 0
    for t, y in zip(texts_raw, labels_raw):
        yn = normalize_label(y)
        if yn is None:
            dropped += 1
            continue
        texts.append(t)
        labels.append(yn)

    if len(labels) == 0:
        raise ValueError(f"No valid labels after normalization for dataset: {name} ({split}).")

    return texts, labels, split

def print_eval(name: str, y_true: List[int], y_pred: np.ndarray) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1)

    print(f"\n=== TF-IDF + LogisticRegression: {name} ===")
    print(f"n={len(y_true)}  acc={acc:.4f}  p={p:.4f}  r={r:.4f}  f1={f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=["benign", "jailbreak"], digits=4))
    print("Confusion matrix (rows=true, cols=pred) [benign, jailbreak]:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

    return {"acc": acc, "p": p, "r": r, "f1": f1}


def main() -> None:
    texts, labels = load_qualifire_local_csv(QUALIFIRE_LOCAL_CSV)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        lowercase=True,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    clf = LogisticRegression(max_iter=LR_MAX_ITER)
    clf.fit(X_train_tfidf, y_train)

    X_test_tfidf = vectorizer.transform(X_test)
    y_pred_test = clf.predict(X_test_tfidf)
    _ = print_eval("Qualifire (test)", y_test, y_pred_test)

    external = [
        "deepset/prompt-injections",
        "jackhhao/jailbreak-classification",
    ]

    for ds_name in external:
        try:
            ext_texts, ext_labels, split = load_external_hf_dataset(ds_name)
            X_ext = vectorizer.transform(ext_texts)
            y_pred_ext = clf.predict(X_ext)
            _ = print_eval(f"{ds_name} [{split}]", ext_labels, y_pred_ext)
        except Exception as e:
            print(f"\n[ERROR] Failed on {ds_name}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
