"""
Single-message triage CLI using saved model without retraining (PF Owner).
Supports --backend ensemble (0.45 TF-IDF + 0.55 8-Class CostWeighted BiLSTM, default), baseline, and neural.
Classic 2017 Kaggle step-by-step style without lambda functions.
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import torch

from neural import BiLSTMMaxPoolClassifier, QUEUES, QUEUES_8, encode_text_with_len

ROOT = Path(__file__).resolve().parent.parent
BASELINE_MODEL = ROOT / "models" / "baseline.joblib"
NEURAL_MODEL = ROOT / "models" / "neural.pt"
NEURAL_VOCAB = ROOT / "models" / "neural_vocab.json"


def is_nonsense_or_empty(text):
    """Return True if message is empty, whitespace-only, or has no real words."""
    if text is None or str(text).strip() == "":
        return True
    words = re.findall(r"[a-zA-Z]{2,}", str(text))
    return len(words) == 0


def get_baseline_probs(text, model_path=BASELINE_MODEL):
    """Return 7-queue probabilities aligned to QUEUES order from TF-IDF baseline."""
    model = joblib.load(model_path)
    raw = model.predict_proba([text])[0]
    classes = list(model.classes_)
    probs = np.zeros(len(QUEUES), dtype=float)
    for j, q in enumerate(QUEUES):
        probs[j] = float(raw[classes.index(q)])
    return probs


def get_neural_probs_8(text, model_path=NEURAL_MODEL, vocab_path=NEURAL_VOCAB):
    """Return 8-class probabilities (7 queues + OUT_OF_SCOPE) from 8-Class CostWeighted BiLSTM."""
    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    model = BiLSTMMaxPoolClassifier(len(vocab), num_classes=len(QUEUES_8))
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    ids, real_len = encode_text_with_len(text, vocab)
    x_tensor = torch.tensor([ids], dtype=torch.long)
    len_tensor = torch.tensor([real_len], dtype=torch.long)
    with torch.no_grad():
        logits = model(x_tensor, len_tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    return probs


def predict_message(text, backend="ensemble", threshold=None):
    """Route a single message to a queue or HUMAN."""
    if is_nonsense_or_empty(text):
        return "HUMAN", 0.0

    if backend == "baseline":
        thr = 0.70 if threshold is None else threshold
        probs = get_baseline_probs(text)
    elif backend == "neural":
        thr = 0.80 if threshold is None else threshold
        probs_8 = get_neural_probs_8(text)
        best_8 = int(np.argmax(probs_8))
        conf_8 = float(probs_8[best_8])
        if QUEUES_8[best_8] == "OUT_OF_SCOPE" or conf_8 < thr:
            return "HUMAN", conf_8
        return QUEUES_8[best_8], conf_8
    else:
        thr = 0.75 if threshold is None else threshold
        probs_8 = get_neural_probs_8(text)
        if QUEUES_8[int(np.argmax(probs_8))] == "OUT_OF_SCOPE":
            return "HUMAN", float(np.max(probs_8[:len(QUEUES)]))
        probs = 0.45 * get_baseline_probs(text) + 0.55 * probs_8[:len(QUEUES)]

    best_idx = int(np.argmax(probs))
    conf = float(probs[best_idx])
    if conf < thr:
        return "HUMAN", conf
    return QUEUES[best_idx], conf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Route one support message.")
    parser.add_argument("--text", type=str, required=True, help="Customer support message")
    parser.add_argument("--backend", choices=["ensemble", "baseline", "neural"], default="ensemble")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    queue, confidence = predict_message(args.text, args.backend, args.threshold)
    print("Queue: %s | Confidence: %.4f" % (queue, confidence))
