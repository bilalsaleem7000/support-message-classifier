"""Train the baseline and DistilBERT, and track every run with MLflow.

Expects train.csv and val.csv (columns: text, label) in --data. The hand-labeled test set is
never used here, so these scores measure agreement with the LLM's labels.

    python training/train.py --data data --lrs 2e-5 3e-5 5e-5 --seeds 42
"""
import argparse
import tempfile
import time
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

LABELS = ["delivery", "returns_refunds", "billing_pricing", "product_issue", "digital_account", "other"]
BASE_MODEL = "distilbert/distilbert-base-uncased"


def log_scores(truth, predicted, seconds):
    mlflow.log_metrics({
        "val_accuracy": accuracy_score(truth, predicted),
        "val_macro_f1": f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0),
        "train_seconds": seconds,
    })
    report = classification_report(truth, predicted, labels=LABELS, output_dict=True, zero_division=0)
    mlflow.log_dict(report, "classification_report.json")


def run_baseline(train, val):
    with mlflow.start_run(run_name="tfidf-logreg"):
        mlflow.log_params({"model": "tfidf+logreg", "C": 1, "ngrams": "1-1", "train_rows": len(train)})
        model = make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2),
                              LogisticRegression(C=1, max_iter=2000, class_weight="balanced"))
        start = time.time()
        model.fit(train["text"], train["label"])
        log_scores(val["label"], model.predict(val["text"]), time.time() - start)


def run_distilbert(train, val, lr, seed, epochs, batch_size):
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                              Trainer, TrainingArguments, set_seed)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    label2id = {label: i for i, label in enumerate(LABELS)}

    def encode(df):
        ds = Dataset.from_dict({"text": df["text"].tolist(), "label": df["label"].map(label2id).tolist()})
        return ds.map(lambda r: tokenizer(r["text"], truncation=True, max_length=128),
                      batched=True, remove_columns=["text"])

    def metrics(p):
        guess = p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(p.label_ids, guess),
                "macro_f1": f1_score(p.label_ids, guess, average="macro")}

    with mlflow.start_run(run_name=f"distilbert-lr{lr:g}-seed{seed}"), tempfile.TemporaryDirectory() as tmp:
        mlflow.log_params({"model": BASE_MODEL, "learning_rate": lr, "seed": seed, "epochs": epochs,
                           "batch_size": batch_size, "train_rows": len(train)})
        args = TrainingArguments(
            tmp, num_train_epochs=epochs, learning_rate=lr, weight_decay=0.01, seed=seed,
            per_device_train_batch_size=batch_size, per_device_eval_batch_size=64,
            eval_strategy="epoch", logging_strategy="epoch", save_strategy="no", report_to="none")
        val_ds = encode(val)
        trainer = Trainer(
            model=AutoModelForSequenceClassification.from_pretrained(
                BASE_MODEL, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=label2id),
            args=args, train_dataset=encode(train), eval_dataset=val_ds, processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)
        start = time.time()
        trainer.train()
        seconds = time.time() - start
        for row in trainer.state.log_history:
            for key in ("loss", "eval_loss", "eval_accuracy", "eval_macro_f1"):
                if key in row:
                    mlflow.log_metric(f"epoch_{key}", row[key], step=round(row["epoch"]))
        guess = trainer.predict(val_ds).predictions.argmax(-1)
        log_scores(val["label"], [LABELS[i] for i in guess], seconds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--lrs", type=float, nargs="*", default=[3e-5])
    p.add_argument("--seeds", type=int, nargs="*", default=[42])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    a = p.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment("support-classifier")
    train, val = pd.read_csv(a.data / "train.csv"), pd.read_csv(a.data / "val.csv")
    if not a.skip_baseline:
        run_baseline(train, val)
    for lr in a.lrs:
        for seed in a.seeds:
            run_distilbert(train, val, lr, seed, a.epochs, a.batch_size)


if __name__ == "__main__":
    main()
