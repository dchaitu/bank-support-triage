# Data audit

Owner: Chaitanya (Data and Evaluation Owner). Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.

Scripts referred to below: `src/data.ipynb` (source of truth for the split) and `src/data.py` (the same steps as a script; it rebuilds `data/splits/train.csv` and `val.csv` byte-identical). Client tools: `client/build_data.py`, `client/accept.py`.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | | | | | |
| Banking77 test | | | | | |
| CLINC150 | | | | | |

Download URLs and row counts come from `client/build_data.py` (`SOURCES`) and the files in `data/raw/`.

- **Did `client/build_data.py` report that every file matches the client's copy?** Yes. The SHA-256 of all three downloads (`banking77_train.csv`, `banking77_test.csv`, `clinc150_data_full.json`) matches `SOURCES` in `client/build_data.py`, and the built `frozen_test.csv` and `field_a.csv` match `EXPECTED_OUTPUT`.
- **Why does the source matter?** Other copies (Kaggle, Hugging Face mirrors) may be deduplicated, re-split, relabelled or re-encoded. If our files differed by a single row, our frozen test would not be the one every other team is scored on, and our numbers could not be compared. The hash check proves we have the exact bytes the client tested against. The original source also carries the licence and the citation we must give.

## 2. Counts and balance

- **Rows per queue** once the official map (`client/intent_to_queue.csv`) is applied: percentages from section 6 of `src/data.ipynb`, counts from `data/splits/train.csv` and `val.csv`.

  | Queue | Train rows | Train % | Validation rows | Validation % |
  |---|---|---|---|---|
  | CHARGES | 2,175 | 25.6 | 384 | 24.1 |
  | CARDS | 2,029 | 23.9 | 357 | 22.4 |
  | TRANSFERS | 1,196 | 14.1 | 212 | 13.3 |
  | TOPUPS | 999 | 11.8 | 175 | 11.0 |
  | ACCOUNT | 860 | 10.1 | 151 | 9.5 |
  | FRAUD | 679 | 8.0 | 119 | 7.5 |
  | CASH | 547 | 6.4 | 96 | 6.0 |
  | OUT_OF_SCOPE | 0 | 0.0 | 100 | 6.3 |
  | **Total** | **8,485** | | **1,594** | |

  Every queue is within 1.5 points between training and validation, because the split is stratified by intent (section 5). All 77 intents mapped to a queue; `src/data.py` stops if one is missing.
- **Messages per intent, smallest and largest five:** open, 10 Dec.
- **Queue mix of training vs the frozen test:** open, 10 Dec.
- **Smallest queue:** CASH, 547 training rows (6.4%). FRAUD is next, at 679 (8.0%). A small queue gives the model fewer examples to learn from, so it usually has lower recall on that queue: its messages drift into larger, similar queues (CASH into CHARGES or CARDS, for example). For FRAUD this matters most, because a fraud message auto-routed to a wrong queue is the costliest error in the client's terms.

## 3. Message length

- **Shortest, median, 95th percentile and longest lengths in words:** open, 10 Dec.
- **The five longest and five shortest messages, and what the system does with each kind and with an empty message:** open, 10 Dec.

## 4. Repeats and conflicts

- **Normalising rule** (`normalize()` in `src/data.py` and section 1 of `src/data.ipynb`): lower-case; every character that is not `a-z` or `0-9` becomes a space (punctuation, currency signs, accented letters); runs of spaces are squeezed to one; the ends are trimmed. Example: `"Cost is  $1.99/- charge?"` becomes `"cost is 1 99 charge"`. This gives the same result as `norm()` in `client/accept.py`, so our repeat count and the client's leak check count the same thing.
- **Repeats after normalising** (section 2 of `src/data.ipynb`): 10,003 rows, 9,972 unique texts, so **31 repeat rows**. After the split, `accept.py leaks` reports **29 repeated texts inside training**.
- **Conflicts** (section 3 of `src/data.ipynb`): **one** text appears with two different intents:

  | Row | Text | Intent | Queue |
  |---|---|---|---|
  | 2002 | Has my top up gone through? | `pending_top_up` | TOPUPS |
  | 3160 | Has my top-up gone through? | `top_up_reverted` | TOPUPS |

- **What we do:**
  - **Repeats: keep**, but always on the same side of the split. The split picks unique normalised texts, not rows, so every copy of a repeat lands in training or in validation, never both. Repeats with the same label are real customer phrasing, not noise.
  - **Conflicts: drop every copy** (2 rows, leaving 10,001). We cannot tell which label is right, and keeping the first copy would let file order decide. Recorded as **DEC-001** in `docs/DECISIONS.md`.

## 5. Overlaps between sets

- **Output of `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`:**

  ```
  Leak check: 8485 training rows, 1594 validation rows (text compared after lower-casing and removing punctuation)
  -------------------------------------------------------------------------------------------------
  Validation rows whose text also appears in training: 0   PASS
  Rows of field_a.csv that appear in training: 0   PASS
  Repeated texts inside training: 29   (for your data audit)
  Training texts that also appear in the frozen test: 0   (decide what to do, and record it)
  -------------------------------------------------------------------------------------------------
  Leak check passed
  ```

- **How the split was built** (sections 4 and 5 of `src/data.ipynb`, `build_split()` in `src/data.py`):
  - **Fraction:** 15% of each intent goes to validation (`VAL_FRACTION = 0.15`).
  - **Stratification:** by intent (77 groups), which also keeps the queue mix balanced (section 2). Every intent has at least 5 validation messages.
  - **Seed:** `SEED = 42`, used for `random.Random` (the per-intent shuffle) and for the final row shuffle before ids are given. Intents and texts are sorted before shuffling, so the order is the same on every run.
  - **Repeats on one side:** the shuffle runs over unique normalised texts, not rows (section 4).
  - **Out of scope:** the 100 messages of `data/oos_val.csv` are added to validation only. `data/oos_train.csv` is not used.
  - **Ids:** `TR00001…` and `VA00001…`.
  - **Result:** 8,485 training rows and 1,594 validation rows (1,494 Banking77 + 100 out of scope).
- **Training texts in the frozen test:** before the fix, `accept.py leaks` reported **22**. Of these, 21 carry the same queue in the frozen test. One does not: "I need to update my address." is ACCOUNT in training but OUT_OF_SCOPE in the frozen test.
  - **What we did:** dropped the 22 rows from training only (section 5 of `src/data.ipynb`). The leak check now reports 0. Validation was not touched, so `val.csv` and its ids are the same as in commit `f4baa0b`.
  - **Why:** a model should not be scored on frozen messages it saw in training, and the address message would teach it to auto-route a message the frozen test counts as out of scope.
  - **How we report it:** **DEC-002** in `docs/DECISIONS.md`.

## 6. A 50-message read for label quality

Done together with the Neural Model Owner.

- **50 messages drawn with a fixed seed; agree / disagree / unsure from two members:** open, 10 Dec.
- **Share of disagreements and where they cluster:** open, 10 Dec.
- **Highest accuracy any model could honestly show, and what that says about a single vendor accuracy figure:** open, 10 Dec.

## 7. What the data lacks for an Indian bank

- **Indian words, payment systems, currency, languages and request types missing from training, with counts:** open, 10 Dec.
- **How field sample B tests this gap, and what result would worry us:** open, 10 Dec.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Drop every copy of a text that carries two different intents (1 text, 2 rows) | DEC-002 | Chaitanya |
| Drop the 22 training texts that also appear in the frozen test; leave validation unchanged | DEC-003 | Chaitanya |
