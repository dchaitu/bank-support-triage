"""Script version of src/data.ipynb.

Run from the repository root:
    python src/data.py

Steps (same as the notebook):
    1. normalise text: lower-case, anything not a-z or 0-9 -> space, squeeze spaces
    2. load Banking77 train and attach the client's queue
    3. drop every copy of a text that carries two different intents (DEC-002)
    4. per intent, send 15% of the unique texts to validation
    5. drop training texts that also appear in the frozen test (DEC-003),
       add data/oos_val.csv to validation, shuffle, add ids
    6. print the queue mix and save data/splits/train.csv and val.csv
    7. run the client's leak check
"""

import argparse
import random
import string
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # the repository root

SEED = 42            # same seed, same split, every run
VAL_FRACTION = 0.15  # 15% of each intent goes to validation

SPLIT_DIR = ROOT / "data" / "splits"
KEEP = string.ascii_lowercase + string.digits


def normalize(text):
    """Lower-case, turn anything that is not a-z or 0-9 into a space, squeeze spaces."""
    text = str(text).lower()
    text = "".join(ch if ch in KEEP else " " for ch in text)
    return " ".join(text.split())


def load_banking77():
    """Banking77 train with the client's queue, a source tag and the normalised text."""
    df = pd.read_csv(ROOT / "data" / "raw" / "banking77_train.csv").rename(columns={"category": "intent"})
    queue_map = pd.read_csv(ROOT / "client" / "intent_to_queue.csv").set_index("intent")["queue"]

    missing = set(df["intent"]) - set(queue_map.index)
    if missing:
        sys.exit(f"STOP: intents with no queue in the client map: {sorted(missing)}")

    df["queue"] = df["intent"].map(queue_map)
    df["source"] = "banking77_train"
    df["norm"] = df["text"].map(normalize)
    print(f"{len(df)} rows, {df['norm'].nunique()} unique texts after normalising, "
          f"{len(df) - df['norm'].nunique()} repeat rows")
    return df


def drop_conflicts(df):
    """Drop every copy of a text that appears with more than one intent."""
    n_intents = df.groupby("norm")["intent"].nunique()
    conflicts = n_intents[n_intents > 1].index
    df = df[~df["norm"].isin(conflicts)]
    print(f"Dropped {len(conflicts)} conflicting text(s); {len(df)} rows left")
    return df


def pick_val_texts(df):
    """Per intent, shuffle the unique texts and send VAL_FRACTION of them to validation."""
    rng = random.Random(SEED)
    val_texts = set()
    for intent in sorted(df["intent"].unique()):          # sorted: same order every run
        texts = sorted(df.loc[df["intent"] == intent, "norm"].unique())
        rng.shuffle(texts)
        k = round(len(texts) * VAL_FRACTION)
        val_texts.update(texts[:k])
    return val_texts


def add_ids(frame, prefix):
    """Fixed shuffle, then ids like TR00001 / VA00001."""
    frame = frame.sample(frac=1, random_state=SEED).reset_index(drop=True)
    frame.insert(0, "id", [f"{prefix}{i:05d}" for i in range(1, len(frame) + 1)])
    return frame


def build_split(df):
    """Return (train, val) with ids."""
    is_val = df["norm"].isin(pick_val_texts(df))
    print(f"Banking77 rows: {int((~is_val).sum())} train, {int(is_val.sum())} validation")

    oos = pd.read_csv(ROOT / "data" / "oos_val.csv")
    oos["intent"] = "out_of_scope"
    oos["source"] = "clinc150_oos_val"

    cols = ["text", "queue", "intent", "source"]
    train = df.loc[~is_val, cols]
    val = pd.concat([df.loc[is_val, cols], oos[cols]])

    frozen_norms = set(pd.read_csv(ROOT / "data" / "frozen_test.csv")["text"].map(normalize))
    in_frozen = train["text"].map(normalize).isin(frozen_norms)
    print(f"Dropped {int(in_frozen.sum())} training rows whose text is also in the frozen test")
    train = train[~in_frozen]

    train = add_ids(train, "TR")
    val = add_ids(val, "VA")
    print(f"train: {len(train)} rows   val: {len(val)} rows")
    return train, val


def save_split(train, val, out_dir):
    """Print the queue mix and write train.csv and val.csv."""
    mix = pd.DataFrame({"train %": train["queue"].value_counts(normalize=True) * 100,
                        "val %": val["queue"].value_counts(normalize=True) * 100}).fillna(0).round(1)
    print(mix)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_csv, val_csv = out_dir / "train.csv", out_dir / "val.csv"
    train.to_csv(train_csv, index=False, lineterminator="\n")
    val.to_csv(val_csv, index=False, lineterminator="\n")
    print("Saved", train_csv, "and", val_csv)
    return train_csv, val_csv


def run_leak_check(train_csv, val_csv):
    """Run the client's leak check; stop if it does not pass."""
    result = subprocess.run(
        [sys.executable, "client/accept.py", "leaks", "--train", str(train_csv), "--val", str(val_csv)],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(result.stdout, result.stderr, sep="")
    if "Leak check passed" not in result.stdout:
        sys.exit("STOP: the client's leak check did not pass.")


def main():
    parser = argparse.ArgumentParser(description="Build data/splits/train.csv and val.csv.")
    parser.add_argument("--out", type=Path, default=SPLIT_DIR,
                        help="folder to write train.csv and val.csv (default: data/splits)")
    args = parser.parse_args()

    df = drop_conflicts(load_banking77())
    train, val = build_split(df)
    train_csv, val_csv = save_split(train, val, args.out.resolve())
    run_leak_check(train_csv, val_csv)


if __name__ == "__main__":
    main()
