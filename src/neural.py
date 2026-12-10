"""
PyTorch 8-Class CostWeightedBiLSTM classifier (NM Owner).
Stage 4 (Day 3) one change from ERROR_SHEET.csv:
  Includes OUT_OF_SCOPE as an 8th class + AdamW(weight_decay=0.01) + label_smoothing=0.05
  to cut oos_as_banking misroutes while keeping FRAUD weight = 3.0.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
QUEUES = ["FRAUD", "CARDS", "CHARGES",
          "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
QUEUES_8 = QUEUES + ["OUT_OF_SCOPE"]

QUEUE8_TO_IDX = {}
for idx, q in enumerate(QUEUES_8):
    QUEUE8_TO_IDX[q] = idx

# --- Settings ---
SEED = 42
MAX_VOCAB = 8000
MIN_FREQ = 2
MAX_LEN = 48
EMBED_DIM = 64
HIDDEN_DIM = 48
BATCH_SIZE = 64
LR = 0.003
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.05
MAX_EPOCHS = 25
PATIENCE = 3
FRAUD_WEIGHT = 3.0
DEFAULT_THRESHOLD = 0.80


def set_seed(seed=SEED):
    """Fix Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize(text):
    """Split text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def build_vocab(texts, max_vocab=MAX_VOCAB, min_freq=MIN_FREQ):
    """Build word -> index dictionary with <PAD>=0 and <UNK>=1."""
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, freq in counts.most_common(max_vocab - 2):
        if freq < min_freq:
            break
        vocab[tok] = len(vocab)
    return vocab


def encode_text_with_len(text, vocab, max_len=MAX_LEN):
    """Convert text string into a fixed-length list of IDs and real token length (>=1)."""
    tokens = tokenize(text)[:max_len]
    ids = []
    for tok in tokens:
        if tok in vocab:
            ids.append(vocab[tok])
        else:
            ids.append(1)  # <UNK>
    real_len = max(1, len(ids))
    while len(ids) < max_len:
        ids.append(0)  # <PAD>
    return ids, real_len


class TriageDataset(Dataset):
    """PyTorch Dataset holding encoded texts, real lengths, and integer labels."""

    def __init__(self, texts, labels, vocab, max_len=MAX_LEN):
        encoded_rows = []
        lengths = []
        for t in texts:
            ids, real_len = encode_text_with_len(t, vocab, max_len)
            encoded_rows.append(ids)
            lengths.append(real_len)
        self.x = torch.tensor(encoded_rows, dtype=torch.long)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.lengths[idx], self.y[idx]


class BiLSTMMaxPoolClassifier(nn.Module):
    """Bidirectional LSTM + Masked Max-Pooling + Dense classifier (8 classes: 7 queues + OOS)."""

    def __init__(self, vocab_size, num_classes=8):
        super(BiLSTMMaxPoolClassifier, self).__init__()
        self.emb = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=0)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_DIM,
                            batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(HIDDEN_DIM * 2, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, word_ids, lengths):
        out, _ = self.lstm(self.emb(word_ids))
        mask = (word_ids != 0).unsqueeze(-1)
        out = out.masked_fill(~mask, -1e9)
        pooled = out.max(dim=1).values
        return self.classifier(pooled)


# Alias for backward compatibility
BankingLSTM = BiLSTMMaxPoolClassifier


def evaluate_loss(model, loader, loss_fn):
    """Compute average loss and accuracy on a DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for bx, blen, by in loader:
            logits = model(bx, blen)
            loss = loss_fn(logits, by)
            total_loss += loss.item() * len(by)
            preds = logits.argmax(dim=1)
            correct += int((preds == by).sum())
            total += len(by)
    return total_loss / float(total), correct / float(total)


def plot_loss_curve(log_df, out_png):
    """Plot train vs. validation loss curve and save PNG."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(log_df["epoch"], log_df["train_loss"],
            marker="o", label="Train loss")
    ax.plot(log_df["epoch"], log_df["val_loss"],
            marker="s", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (FRAUD 3x, 8-Class)")
    ax.set_title("8-Class CostWeighted BiLSTM: Train vs Validation Loss")
    ax.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print("Saved loss curve to %s" % out_png)


def predict_probs(model, texts, vocab):
    """Return softmax probability matrix [N, 8] (7 queues + OUT_OF_SCOPE) for a list of texts."""
    model.eval()
    encoded_rows = []
    lengths = []
    for t in texts:
        ids, real_len = encode_text_with_len(t, vocab, MAX_LEN)
        encoded_rows.append(ids)
        lengths.append(real_len)
    x_tensor = torch.tensor(encoded_rows, dtype=torch.long)
    len_tensor = torch.tensor(lengths, dtype=torch.long)
    with torch.no_grad():
        logits = model(x_tensor, len_tensor)
        probs = torch.softmax(logits, dim=1).numpy()
    return probs


def predict_file(input_csv, out_csv, model_path, vocab_path, threshold):
    """Run saved 8-Class CostWeighted BiLSTM model on input CSV; OOS or < thr -> HUMAN."""
    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    model = BiLSTMMaxPoolClassifier(len(vocab), num_classes=len(QUEUES_8))
    model.load_state_dict(torch.load(
        model_path, map_location="cpu", weights_only=True))

    df = pd.read_csv(input_csv)
    probs = predict_probs(model, df["text"].fillna("").tolist(), vocab)

    preds = []
    confs = []
    for i in range(len(df)):
        best_idx = int(np.argmax(probs[i]))
        best_prob = float(probs[i][best_idx])
        if QUEUES_8[best_idx] == "OUT_OF_SCOPE" or best_prob < threshold:
            preds.append("HUMAN")
        else:
            preds.append(QUEUES_8[best_idx])
        confs.append(round(best_prob, 4))

    out_df = pd.DataFrame(
        {"id": df["id"], "queue": preds, "confidence": confs})
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print("Wrote %d neural predictions (threshold=%.2f) to %s" %
          (len(out_df), threshold, out_csv))


def sweep_neural_thresholds(probs, val_df, sweep_csv):
    """Sweep confidence thresholds on validation and save trade-off metrics."""
    gold = val_df["queue"].values
    n = len(gold)
    records = []
    thresholds = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    for thr in thresholds:
        auto_count = 0
        mis_count = 0
        fraud_missed = 0
        oos_auto = 0
        humans = 0
        for i in range(n):
            best_idx = int(np.argmax(probs[i]))
            best_prob = float(probs[i][best_idx])
            if QUEUES_8[best_idx] != "OUT_OF_SCOPE" and best_prob >= thr:
                pred = QUEUES_8[best_idx]
                auto_count += 1
                if pred != gold[i]:
                    mis_count += 1
                if gold[i] == "FRAUD" and pred != "FRAUD":
                    fraud_missed += 1
                if gold[i] == "OUT_OF_SCOPE":
                    oos_auto += 1
            else:
                humans += 1

        cost = (mis_count * 40 + humans * 12 +
                fraud_missed * 2000) / float(n) * 1000.0
        auto_share = auto_count / float(n)
        mis_rate = mis_count / float(auto_count) if auto_count > 0 else 0.0
        records.append({
            "threshold": thr,
            "auto_share": round(auto_share, 4),
            "misroute_rate": round(mis_rate, 4),
            "fraud_missed": fraud_missed,
            "oos_auto": oos_auto,
            "cost_per_1000": round(cost, 2),
        })

    sweep_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(sweep_csv, index=False)
    print("Saved neural threshold sweep to %s" % sweep_csv)


def train_full(train_csv, val_csv, model_out, vocab_out, threshold):
    """Train 8-Class CostWeightedBiLSTM with AdamW, label smoothing, and early stopping."""
    set_seed(SEED)
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    tr_all = train_df[train_df["queue"].isin(QUEUE8_TO_IDX)].copy()
    va_all = val_df[val_df["queue"].isin(QUEUE8_TO_IDX)].copy()

    tr_texts = tr_all["text"].fillna("").tolist()
    tr_labels = [QUEUE8_TO_IDX[q] for q in tr_all["queue"]]
    va_texts = va_all["text"].fillna("").tolist()
    va_labels = [QUEUE8_TO_IDX[q] for q in va_all["queue"]]

    vocab = build_vocab(tr_texts)
    tr_ds = TriageDataset(tr_texts, tr_labels, vocab)
    va_ds = TriageDataset(va_texts, va_labels, vocab)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = BiLSTMMaxPoolClassifier(len(vocab), num_classes=len(QUEUES_8))
    class_weights = torch.tensor(
        [FRAUD_WEIGHT, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=LABEL_SMOOTHING)

    best_val_loss = float("inf")
    best_epoch = 0
    wait = 0
    logs = []
    model_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, blen, by in tr_loader:
            optimizer.zero_grad()
            logits = model(bx, blen)
            loss = loss_fn(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)

        tr_loss = total_loss / float(len(tr_ds))
        va_loss, va_acc = evaluate_loss(model, va_loader, loss_fn)
        logs.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "val_loss": round(va_loss, 4),
            "val_acc": round(va_acc, 4),
        })
        print("Epoch %02d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f" %
              (epoch, tr_loss, va_loss, va_acc))

        if va_loss < best_val_loss - 0.0005:
            best_val_loss = va_loss
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), model_out)
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping triggered at epoch %d (best epoch=%d, val_loss=%.4f)" % (
                    epoch, best_epoch, best_val_loss))
                break

    vocab_out.parent.mkdir(parents=True, exist_ok=True)
    with open(vocab_out, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)

    log_df = pd.DataFrame(logs)
    log_csv = ROOT / "results" / "val" / "neural_loss_log.csv"
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(log_csv, index=False)
    plot_loss_curve(log_df, ROOT / "docs" / "neural_loss_curve.png")

    model.load_state_dict(torch.load(
        model_out, map_location="cpu", weights_only=True))
    val_probs = predict_probs(model, val_df["text"].fillna("").tolist(), vocab)
    sweep_neural_thresholds(val_probs, val_df, ROOT /
                            "results" / "val" / "neural_sweep.csv")
    predict_file(val_csv, ROOT / "results" / "val" /
                 "neural.csv", model_out, vocab_out, threshold)

    preds_thr = []
    for i in range(len(val_probs)):
        best_idx = int(np.argmax(val_probs[i]))
        if QUEUES_8[best_idx] == "OUT_OF_SCOPE" or float(val_probs[i][best_idx]) < threshold:
            preds_thr.append("HUMAN")
        else:
            preds_thr.append(QUEUES_8[best_idx])
    print("\nPer-class Precision & Recall at threshold=%.2f:" % threshold)
    print(classification_report(
        val_df["queue"].values, preds_thr, labels=QUEUES, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT /
                        "data" / "splits" / "train.csv")
    parser.add_argument("--val", type=Path, default=ROOT /
                        "data" / "splits" / "val.csv")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "models" / "neural.pt")
    parser.add_argument("--vocab", type=Path, default=ROOT /
                        "models" / "neural_vocab.json")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.predict_only:
        predict_file(args.input, args.out, args.model,
                     args.vocab, args.threshold)
    else:
        train_full(args.train, args.val, args.model,
                   args.vocab, args.threshold)
