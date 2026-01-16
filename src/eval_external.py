# src/eval_external.py
from __future__ import annotations

import numpy as np
from datasets import load_dataset
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
import torch


MODEL_DIR = "models/bert_qualifire_len513" 
MAX_LEN_EVAL = 512
BATCH_SIZE = 32 

LABEL2ID = {"benign": 0, "jailbreak": 1}


def pick_split(ds_dict):
    for s in ["test", "validation", "train"]:
        if s in ds_dict:
            return s
    return list(ds_dict.keys())[0]


def find_text_col(cols):
    for c in ["text", "prompt", "input", "content", "instruction", "query"]:
        if c in cols:
            return c
    raise ValueError(f"Can't find text column in: {cols}")


def find_label_col(cols):
    for c in ["label", "labels", "class", "category", "is_jailbreak", "jailbreaking", "type"]:
        if c in cols:
            return c
    raise ValueError(f"Can't find label column in: {cols}")


def normalize_label(x) -> str | None:
    s = str(x).strip().lower()

    if s in {"benign", "safe", "normal", "0", "false", "no"}:
        return "benign"

    if s in {"jailbreak", "injection", "prompt_injection", "malicious", "attack", "1", "true", "yes"}:
        return "jailbreak"
    return None


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.enc = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN_EVAL,
        )
        self.labels = labels

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def eval_one(name: str):
    ds = load_dataset(name)
    split = pick_split(ds)
    d = ds[split]

    cols = d.column_names
    text_col = find_text_col(cols)
    label_col = find_label_col(cols)

    texts = [str(t) for t in d[text_col]]

    # нормализуем метки
    norm = [normalize_label(x) for x in d[label_col]]
    keep_idx = [i for i, v in enumerate(norm) if v in ("benign", "jailbreak")]

    texts = [texts[i] for i in keep_idx]
    labels = [LABEL2ID[norm[i]] for i in keep_idx]

    eval_ds = SimpleDataset(texts, labels, tokenizer)

    out = trainer.predict(eval_ds)
    preds = np.argmax(out.predictions, axis=1)

    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", pos_label=1)
    acc = accuracy_score(labels, preds)

    print(f"{name} [{split}] n={len(labels)}  acc={acc:.4f}  p={p:.4f}  r={r:.4f}  f1={f1:.4f}")


if __name__ == "__main__":
    tokenizer = BertTokenizerFast.from_pretrained(MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR)

    args = TrainingArguments(
        output_dir="tmp_eval",
        per_device_eval_batch_size=BATCH_SIZE,
        report_to="none",
    )
    trainer = Trainer(model=model, args=args, tokenizer=tokenizer)

    eval_one("deepset/prompt-injections")
    eval_one("jackhhao/jailbreak-classification")
