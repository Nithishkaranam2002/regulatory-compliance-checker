from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

DATA_PATH = Path("data") / "ledgar_clauses.csv"
MODELS_DIR = Path("models")
RESULTS_DIR = Path("results")


def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_processed_data() -> DatasetDict:
    """
    Load the preprocessed LEDGAR data from CSV and return a DatasetDict
    with train / validation / test splits.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python main.py --mode prep` first."
        )

    df = pd.read_csv(DATA_PATH)
    required_cols = {"text", "label", "split"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns {required_cols}, found {df.columns}")

    train_df = df[df["split"] == "train"][["text", "label"]].reset_index(drop=True)
    val_df = df[df["split"] == "validation"][["text", "label"]].reset_index(drop=True)
    test_df = df[df["split"] == "test"][["text", "label"]].reset_index(drop=True)

    ds_train = Dataset.from_pandas(train_df)
    ds_val = Dataset.from_pandas(val_df)
    ds_test = Dataset.from_pandas(test_df)

    return DatasetDict(train=ds_train, validation=ds_val, test=ds_test)


def tokenize_datasets(dataset_dict: DatasetDict, tokenizer, max_length: int = 128):
    """
    Tokenize all splits with the given tokenizer.
    """

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = dataset_dict.map(tokenize_fn, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format("torch")
    return tokenized


def compute_metrics(eval_pred):
    """
    Compute accuracy, weighted precision, recall, F1, and attempt multi-class ROC–AUC.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    # ROC–AUC for multi-class (ignore if it fails)
    try:
        probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
        auc = roc_auc_score(labels, probs, multi_class="ovr", average="weighted")
    except Exception:
        auc = float("nan")

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
    }


def plot_confusion_matrix(y_true, y_pred, out_path: Path, title: str) -> None:
    """
    Save a confusion matrix plot for qualitative analysis.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)


def train_single_model(model_name: str, num_epochs: int = 2, batch_size: int = 8):
    """
    Fine-tune a single transformer model on the LEDGAR dataset and
    save metrics, predictions, and confusion matrix.
    """
    set_seed(42)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    model_slug = model_name.replace("/", "_")
    output_dir = MODELS_DIR / model_slug

    print(f"\n=== Training model: {model_name} ===")

    ds = load_processed_data()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenized = tokenize_datasets(ds, tokenizer)

    num_labels = len(set(ds["train"]["label"]))
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )

    # For transformers 4.57.3, `eval_strategy` is accepted here
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",          # evaluate at the end of each epoch
        save_strategy="epoch",          # save checkpoint at each epoch
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        num_train_epochs=num_epochs,
        weight_decay=0.01,
        logging_dir=str(RESULTS_DIR / f"logs_{model_slug}"),
        logging_strategy="steps",
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Save best model & tokenizer
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Evaluate on test set
    print("\n▶ Evaluating on test set...")
    test_results = trainer.predict(tokenized["test"])
    metrics = compute_metrics((test_results.predictions, test_results.label_ids))

    metrics_path = RESULTS_DIR / f"metrics_{model_slug}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"✔ Saved metrics to {metrics_path}")

    # Save predictions for analysis
    y_true = test_results.label_ids
    y_pred = np.argmax(test_results.predictions, axis=-1)

    preds_df = pd.DataFrame(
        {
            "true_label": y_true,
            "pred_label": y_pred,
        }
    )
    preds_path = RESULTS_DIR / f"predictions_{model_slug}.csv"
    preds_df.to_csv(preds_path, index=False)
    print(f"✔ Saved predictions to {preds_path}")

    # Confusion matrix
    cm_path = RESULTS_DIR / f"confusion_matrix_{model_slug}.png"
    plot_confusion_matrix(y_true, y_pred, cm_path, title=model_name)
    print(f"✔ Saved confusion matrix plot to {cm_path}")

    print(f"=== Done training {model_name} ===")
    return metrics_path


def train_all():
    """
    Train all models we want to compare:
    - BERT-base (general baseline)
    - RoBERTa-base (stronger general baseline)
    - Legal-BERT (domain-specific)
    """
    model_names = [
        "bert-base-uncased",
        "roberta-base",
        "nlpaueb/legal-bert-base-uncased",
    ]

    for name in model_names:
        try:
            train_single_model(name)
        except Exception as e:
            print(f" Error training {name}: {e}")


if __name__ == "__main__":
    train_all()
