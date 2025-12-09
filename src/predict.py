

from pathlib import Path
from typing import Dict, Any
import json

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODELS_DIR = Path("models")
DATA_DIR = Path("data")
LABEL_MAP_PATH = DATA_DIR / "ledgar_label_map.json"


def build_or_load_label_map() -> dict:
    """
    Build or load a mapping from label id (int) -> label name (string).

    For LEDGAR, the dataset we are using has integer labels only.
    Since we don't have human-readable names here, we map:
      0 -> "class_0"
      1 -> "class_1"
      ...
    This is still useful for the report and debugging.
    """
    if LABEL_MAP_PATH.exists():
        with open(LABEL_MAP_PATH, "r") as f:
            return json.load(f)

    csv_path = DATA_DIR / "ledgar_clauses.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            "data/ledgar_clauses.csv not found. Run `python main.py --mode prep` first."
        )

    df = pd.read_csv(csv_path)
    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column in ledgar_clauses.csv")

    unique_labels = sorted(df["label"].unique())
    label_map = {int(i): f"class_{int(i)}" for i in unique_labels}

    LABEL_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(label_map, f, indent=2)

    return label_map


def load_model(model_slug: str):
    """
    model_slug should match the model id we used during training, e.g.:

    - "bert-base-uncased"
    - "nlpaueb/legal-bert-base-uncased"

    We convert '/' to '_' to get the folder name under models/.
    """
    folder_name = model_slug.replace("/", "_")
    model_path = MODELS_DIR / folder_name
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model path {model_path} not found. Train the model first with `--mode train`."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.eval()
    return tokenizer, model


def predict_clause(
    text: str,
    model_slug: str = "nlpaueb/legal-bert-base-uncased",
) -> Dict[str, Any]:
    """
    Run inference on a single clause and return:
    - original text
    - predicted label id (int)
    - predicted label name (e.g., "class_12")
    - full probability distribution
    - model used
    """
    tokenizer, model = load_model(model_slug)
    label_map = build_or_load_label_map()

    inputs = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs_tensor = torch.softmax(logits, dim=-1).squeeze(0)
        probs = probs_tensor.tolist()
        pred_label_id = int(torch.argmax(probs_tensor).item())

    return {
        "text": text,
        "pred_label_id": pred_label_id,
        "pred_label_name": label_map.get(pred_label_id, f"class_{pred_label_id}"),
        "probs": probs,
        "model": model_slug,
    }


if __name__ == "__main__":
    example = "We will delete your personal data after 30 days."
    result = predict_clause(example)
    print(result)
