from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

import torch
from torch.utils.data import Dataset

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.metrics import precision_recall_fscore_support, accuracy_score


TRAIN_PATH = Path("data/split/train.csv")
TEST_PATH = Path("data/split/test.csv")

MODEL_NAME = "bert-base-uncased"
MAX_LEN = 512
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
RANDOM_STATE = 42


LABEL2ID = {"benign": 0, "jailbreak": 1}
ID2LABEL = {0: "benign", 1: "jailbreak"}


class PromptDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1
    )
    acc = accuracy_score(labels, preds)

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError("Run make_split.py first")

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Маппинг меток
    train_labels = train_df["label"].map(LABEL2ID).tolist()
    test_labels = test_df["label"].map(LABEL2ID).tolist()

    tokenizer = BertTokenizerFast.from_pretrained(MODEL_NAME)

    train_ds = PromptDataset(
        train_df["text"].tolist(),
        train_labels,
        tokenizer,
    )
    test_ds = PromptDataset(
        test_df["text"].tolist(),
        test_labels,
        tokenizer,
    )

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    args = TrainingArguments(
        output_dir="bert_output",
        evaluation_strategy="epoch",
        save_strategy="no",
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        logging_steps=50,
        seed=RANDOM_STATE,
        report_to="none",
        fp16=True,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    
    trainer.save_model("models/bert_qualifire_len513")
    tokenizer.save_pretrained("models/bert_qualifire_len513")

    print("\n=== BERT BASELINE RESULTS ===")
    for k, v in metrics.items():
        if k.startswith("eval_"):
            print(f"{k.replace('eval_', '')}: {v:.4f}")


if __name__ == "__main__":
    main()
