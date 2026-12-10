# BankTriage: support inbox triage for an Indian digital bank

Our operations and triage teams use BankTriage to route every incoming customer support message into one of seven banking queues (`FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, `CASH`) or hand uncertain and out-of-scope messages to `HUMAN`. On the frozen test (`results/final/neural.json`), our 8-Class `CostWeighted BiLSTM` cuts triage cost from Rs 12,000 per 1,000 messages to **Rs 4,733 per 1,000**—saving the bank **Rs 7,267 per 1,000 messages** (a 60.6% reduction) while passing all five client terms.

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

Frozen-test runs at tag `v1-freeze`, commit `06884a6`, written by `client/accept.py test`.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 84 | 9 | 22.6% | 71.5% | Rs 59,593 | FAIL |
| TF-IDF plus logistic regression (`0.70`) | 4 | 18 | 1.7% | 71.6% | Rs 6,269 | PASS |
| PyTorch 8-Class `CostWt BiLSTM` (`0.80`) | **3** | 22 | 2.0% | **80.7%** | **Rs 4,733** | **PASS** |
| Hybrid Ensemble `0.45/0.55` (`0.75`) | 4 | **12** | **1.0%** | 76.3% | Rs 5,522 | PASS |

We recommend the bank ships the **PyTorch 8-Class `CostWeighted BiLSTM`** (`threshold = 0.80`), which achieves the lowest cost (**Rs 4,733 per 1,000 messages**) and fewest missed frauds (`3 of 240`), with the Hybrid Ensemble (`1.0%` misroutes, Rs 5,522 / 1,000) as a conservative alternative.

## How to run it

```
bash setup.sh                                                                 # CPU-only PyTorch and libraries (~1 min)
python client/build_data.py                                                   # downloads and checks data (~15 s)
python src/predict.py --text "My card was stolen please block it"             # route one message, no training (~1 s)
python src/data.py; python src/baseline.py --threshold 0.70; python src/neural.py; python src/ensemble.py  # reproduce results (~1 min)
python src/chart.py; python src/business_metrics.py --day all                 # regenerate charts & matrices (~3 s)
```

All commands run in under two minutes total on CPU.

## Architecture

```mermaid
flowchart LR
  M[Incoming message] --> G{Empty or nonsense?}
  G -- Yes --> H[HUMAN: Rs 12]
  G -- No --> B[TF-IDF + LogReg & 8-Class CostWt BiLSTM]
  B --> O{OOS predicted or conf < threshold?}
  O -- Yes --> H
  O -- No --> Q[Route to 1 of 7 Queues]
```

Saved models (`models/baseline.joblib`, `models/neural.pt`, `models/neural_vocab.json`) are loaded by `src/predict.py` and scored by `client/accept.py` using settings defined in `src/neural.py`, `src/baseline.py`, and `src/ensemble.py`.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline operating point `0.70` | `0.55` (4/160 fraud), `0.60` (3/160 fraud), `0.75` (69.2% auto) | `docs/DECISIONS.md` DEC-001 |
| Neural operating point `0.80` (`BankingLSTM`) | `0.65` (Rs 24,641), `0.70` (Rs 21,676), `0.75` (Rs 21,634) | `docs/DECISIONS.md` DEC-002 |
| Hybrid Ensemble `0.45 TF-IDF + 0.55 CostWt BiLSTM` (`thr=0.75`) | `0.30/0.70` (11/100 OOS), `0.70/0.30` (2/160 fraud, Rs 5,184) | `docs/DECISIONS.md` DEC-003 |
| Stage 4 one change: 8-Class `CostWt BiLSTM` (`w/ OOS`, `AdamW`, `label_smoothing=0.05`) | 7-class `CostWt BiLSTM` (23/100 OOS, 4.3% misroutes, Rs 4,015) -> 8-class (2/100 OOS, 1.4% misroutes, Rs 3,441) | `docs/DECISIONS.md` DEC-004 |

**Stopping rule for the neural model:** Early stopping with `patience = 3` on validation loss (`min_delta = 0.0005`); 8-Class `CostWeighted BiLSTM+MaxPool` (`FRAUD weight = 3.0`) stopped at **epoch 15** using the best checkpoint from **epoch 12** (`val_loss = 0.4352`, `val_acc = 0.9460`).

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for another dataset | Baseline (`0.70`): 39.4% auto, 1.4% misroutes, Rs 18,600 / 1,000. Neural (`0.80`): 73.6% auto, 12.1% misroutes, Rs 56,722 / 1,000. Ensemble (`0.75`): 54.7% auto, 3.0% misroutes, Rs 22,767 / 1,000. | `results/field/a_baseline.json`, `results/field/a_neural.json`, `results/field/a_ensemble.json` |
| B | 36 messages written by people outside the team; labeller agreement 92% (kappa 0.90) | Baseline (`0.70`): 55.6% auto, 0.0% misroutes, Rs 5,333 / 1,000. Neural (`0.80`): 69.4% auto, 16.0% misroutes, Rs 8,111 / 1,000. Ensemble (`0.75`): 58.3% auto, 4.8% misroutes, 0/5 fraud, 0/4 OOS, Rs 6,111 / 1,000. | `results/field/b_baseline.json`, `results/field/b_neural.json`, `results/field/b_ensemble.json`, `results/field/field_b_agree.txt` |

Both field samples show that domain shift (CLINC150 phrasing in A; Indian banking terms like UPI, NEFT, IMPS, and RuPay in B) lowers baseline auto-routing coverage and increases neural misroutes. Neither model generalizes out-of-the-box without Stage 4 error-sheet tuning.

## Known limitations

- **Domain shift to Indian phrasing:** Banking77 lacks Indian payment terms (`UPI`, `NEFT`, `IMPS`, `RuPay`, `Aadhaar`), lowering auto-routing on Field Sample B (`61.1%` vs `83.1%` on validation).
- **CLINC150 wording shift (Field Sample A):** Auto-routing drops to `56.9%` (`neural`) and `45.6%` (`ensemble`) on unseen phrasing.
- **No live Freshdesk webhook or multi-turn state:** Single-message CLI only (`src/predict.py`).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| | | Data and Evaluation Owner | |
| | | Baseline and Operating-Point Owner | |
| | | Neural Model Owner | |
| | | Product and Field Owner | |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`, ~8:30 (dummy placeholder for Stage 3). Chapters: `00:00` PF, Ch 1 (`video/CHAPTER_1.txt`); `01:00` DE, Ch 2 (`video/CHAPTER_2.txt`); `02:30` BO, Ch 3 (`video/CHAPTER_3.txt`); `04:00` NM, Ch 4 (`video/CHAPTER_4.txt`); `05:30` PF, Ch 5 (`video/CHAPTER_5.txt`); `07:00` Team, Ch 6 (`video/CHAPTER_6.txt`).

Top-up video, `video/topup.mp4`, <length>. Changes shown, each with its commits: <change: commit hashes>; <...>.

## How we used AI

We used AI coding assistance for boilerplate scaffolding, 10-minute sprint checklists, Kaggle-style refactoring, and experiment comparisons (`neural_experiments_kaggle_2017.ipynb`). We rejected complex transformer deployments (`mBERT`) due to CPU runtime and the 50 MiB model-size limit, and verified all metrics using `client/accept.py`. Session logs and prompts are stored in `ai/`.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged..
