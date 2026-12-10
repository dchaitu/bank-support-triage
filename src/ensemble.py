"""
Hybrid Ensemble: 0.45 TF-IDF + 0.55 8-Class CostWeighted BiLSTM (BO Owner).
Blends saved baseline.joblib and 8-class neural.pt probabilities at threshold 0.75.
If the neural model predicts OUT_OF_SCOPE (index 7), routes safely to HUMAN.
Classic 2017 Kaggle step-by-step style without lambda functions.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from neural import BiLSTMMaxPoolClassifier, QUEUES, QUEUES_8, predict_probs

ROOT = Path(__file__).resolve().parent.parent
BASELINE_MODEL = ROOT / "models" / "baseline.joblib"
NEURAL_MODEL = ROOT / "models" / "neural.pt"
NEURAL_VOCAB = ROOT / "models" / "neural_vocab.json"

DEFAULT_W_TFIDF = 0.45
DEFAULT_W_NEURAL = 0.55
DEFAULT_THRESHOLD = 0.75


def predict_ensemble_file(
    input_csv,
    out_csv,
    w_tfidf=DEFAULT_W_TFIDF,
    w_neural=DEFAULT_W_NEURAL,
    threshold=DEFAULT_THRESHOLD,
):
    """Run TF-IDF + 8-Class CostWeighted BiLSTM blend on input CSV and write id,queue,confidence."""
    df = pd.read_csv(input_csv)
    texts = df["text"].fillna("").tolist()

    # Step 1: TF-IDF + Logistic Regression probabilities aligned to QUEUES order
    tfidf_pipe = joblib.load(BASELINE_MODEL)
    tfidf_raw = tfidf_pipe.predict_proba(texts)
    tfidf_classes = list(tfidf_pipe.classes_)
    tfidf_probs = np.zeros((len(df), len(QUEUES)), dtype=float)
    for j, q in enumerate(QUEUES):
        tfidf_probs[:, j] = tfidf_raw[:, tfidf_classes.index(q)]

    # Step 2: 8-Class CostWeighted BiLSTM probabilities (first 7 = queues, index 7 = OUT_OF_SCOPE)
    with open(NEURAL_VOCAB, encoding="utf-8") as f:
        vocab = json.load(f)
    neural_model = BiLSTMMaxPoolClassifier(len(vocab), num_classes=len(QUEUES_8))
    neural_model.load_state_dict(torch.load(NEURAL_MODEL, map_location="cpu", weights_only=True))
    neural_probs_8 = predict_probs(neural_model, texts, vocab)
    neural_probs_7 = neural_probs_8[:, :len(QUEUES)]

    # Step 3: Weighted probability blend over the 7 banking queues
    blend_probs = w_tfidf * tfidf_probs + w_neural * neural_probs_7

    preds = []
    confs = []
    for i in range(len(df)):
        neural_top = int(np.argmax(neural_probs_8[i]))
        best_idx = int(np.argmax(blend_probs[i]))
        best_prob = float(blend_probs[i][best_idx])
        if QUEUES_8[neural_top] == "OUT_OF_SCOPE" or best_prob < threshold:
            preds.append("HUMAN")
        else:
            preds.append(QUEUES[best_idx])
        confs.append(round(best_prob, 4))

    out_df = pd.DataFrame({"id": df["id"], "queue": preds, "confidence": confs})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(
        "Wrote %d ensemble predictions (w_tfidf=%.2f, w_neural=%.2f, thr=%.2f) to %s"
        % (len(out_df), w_tfidf, w_neural, threshold, out_csv)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "splits" / "val.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "val" / "ensemble.csv")
    parser.add_argument("--w-tfidf", type=float, default=DEFAULT_W_TFIDF)
    parser.add_argument("--w-neural", type=float, default=DEFAULT_W_NEURAL)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    predict_ensemble_file(args.input, args.out, args.w_tfidf, args.w_neural, args.threshold)
