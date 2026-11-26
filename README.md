# TxnGuard: Fraud Detection for Mobile Money Transactions

SICIP Machine Learning & Deep Learning final project, BRAC University
**Domain:** AI-powered fraud detection system
**Author:** Redowanul Akbar (1000129290)

TxnGuard is a machine learning system that detects fraudulent mobile money transactions. It is trained on
PaySim, a synthetic dataset modelled on real mobile financial service logs. Four classifiers that handle the
heavy class imbalance in different ways are compared, a fifth (ablation) run measures how much the results
depend on a quirk of the simulator, and every training run is tracked with MLflow. The best
model is served through a Dockerized Streamlit app. In the app you can upload a CSV/Excel file of transactions
(or type in a single transaction) and get back a fraud probability, a Normal/Suspicious label, and the top
risk indicators behind each prediction.

| | |
|---|---|
| **Input** | One or more transactions: `step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest` |
| **Output** | Fraud probability (0-1), label (Normal / Suspicious), top 3 risk indicators per transaction |
| **Best model** | Random forest with undersampling: test AUPRC 1.0000, recall 99.5%, precision 100% (4,238 of 4,260 frauds caught, 0 false alarms) |

---

## 1. Dataset

- **Name:** PaySim: Synthetic Financial Datasets For Fraud Detection
- **Source:** https://www.kaggle.com/datasets/ealaxi/paysim1 (Lopez-Rojas, Elmir & Axelsson, 2016)
- **Size:** 6,362,620 transactions over 744 hourly steps (30 days), 8,213 fraud cases (0.13%)
- **Type:** tabular. Target column `isFraud` (0 = legitimate, 1 = fraud)
- **Why it fits:** PaySim was generated from one month of real logs from a mobile money service in an African
  country, so it reproduces the transaction types (CASH_IN, CASH_OUT, PAYMENT, TRANSFER, DEBIT) and the class
  imbalance of a real mobile financial service, while containing no personal data.

The dataset is **not** in this repository. `src/data_download.py` fetches it into `data/paysim.csv`.

## 2. Setup

Python 3.10-3.12 (developed with 3.10 on Windows; the Docker image uses 3.11).

```bash
git clone https://github.com/<your-username>/txnguard.git
cd txnguard
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

**Kaggle access:** download an API token from https://www.kaggle.com/settings ("Create New Token") and either
put `kaggle.json` in `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`) or set the environment
variables `KAGGLE_USERNAME` and `KAGGLE_KEY`.

## 3. Pipeline commands

| Step | Command |
|---|---|
| Fetch data into `data/` | `python src/data_download.py` |
| Train all runs (MLflow) | `python src/train.py --config configs/config.yaml` |
| Train a single run | `python src/train.py --config configs/config.yaml --run xgboost_deep` |
| Start MLflow UI | `mlflow ui --backend-store-uri mlruns --host 0.0.0.0 --port 5000` |
| Evaluate best model | `python src/evaluate.py --config configs/config.yaml` |
| Predict from the CLI | `python src/predict.py --input samples/sample_transactions.csv` |
| Run the app locally | `streamlit run app/app.py` |
| Build Docker image | `docker build -t txnguard-app:1.0 .` |
| Run Docker app | `docker run -p 8501:8501 txnguard-app:1.0` |

For a quick test of the code without Kaggle, `python src/data_download.py --synthetic` writes a small fake
file with the PaySim schema. Results from that file mean nothing; it only checks that the code runs.

## 4. Method

### Preprocessing (`src/features.py`)
- Only `TRANSFER` and `CASH_OUT` rows are modelled: all 8,213 fraud cases in PaySim are of these two types.
  The other types get probability 0 from a rule in the prediction pipeline, and the app says so.
- `nameOrig`, `nameDest` and `isFlaggedFraud` are dropped (IDs, and an existing rule-based flag).
- Engineered features: balance errors for sender and receiver (`old - amount - new`), sender account emptied,
  receiver balance zero before and after, amount relative to sender balance, hour of day (`step % 24`),
  and a TRANSFER indicator.
- **Time-based split** on `step`: the last 20% of transactions form the test set and the last 10% of the
  remainder form the validation set. The model is always scored on transactions that happen later than
  the ones it learned from.
- Logistic regression additionally gets a signed `log1p` transform and standard scaling (sklearn `Pipeline`).

### Models and imbalance handling (`src/train.py`, `configs/config.yaml`)
| Run | Model | How imbalance is handled |
|---|---|---|
| `logreg_balanced` | Logistic regression (baseline) | `class_weight="balanced"` |
| `random_forest_undersampled` | Random forest, 150 trees, depth 10 | random undersampling of legit rows to 10% + `balanced_subsample` |
| `xgboost_shallow` | XGBoost, depth 4, 300 rounds, lr 0.1 | `scale_pos_weight = #legit / #fraud` |
| `xgboost_deep` | XGBoost, depth 8, 400 rounds, lr 0.05 | `scale_pos_weight = #legit / #fraud` |
| `xgboost_shallow_no_balance_checks` | Ablation: `xgboost_shallow` without the 3 balance-check features | same; not eligible for selection |

The decision threshold of each model is the one that maximises F1 on the validation set. The best model is
picked among the four full-feature runs by **validation AUPRC** (area under the precision-recall curve; validation F1 breaks ties), which is the standard metric when
positives are rare; accuracy is useless here because predicting "legit" for everything gives 99.9%.
The test set is used only for reporting.

## 5. MLflow tracking

Each entry in `configs/config.yaml` is one MLflow run in the experiment `txnguard-fraud-detection`.
Logged per run:
- **Parameters:** model type, hyperparameters, undersampling fraction, split sizes, step ranges, fraud rates
- **Metrics:** validation and test AUPRC, ROC-AUC, precision, recall, F1, TP/FP/FN/TN, threshold, training
  time. XGBoost runs also log the validation AUPRC and log-loss after every boosting round (`curve_val_*`),
  which shows up as a training curve in the UI.
- **Artifacts:** PR curve, ROC curve, confusion matrix, feature importance plot, `metrics.json`, the config
  file, and the model itself (MLflow sklearn flavour with signature and input example)
- **Tag:** `best_model=true` on the selected run

```bash
mlflow ui --backend-store-uri mlruns --port 5000     # then open http://localhost:5000
```

The `mlruns/` folder is committed so reviewers can inspect the runs.

![MLflow runs](screenshots/mlflow_runs.png)
![MLflow training curves](screenshots/training_results.png)

## 6. Evaluation

`python src/evaluate.py` scores the best model on the held-out test set and writes
`artifacts/metrics.json`, PR/ROC/confusion-matrix plots and `artifacts/run_comparison.csv`.

Time-based split: train steps 1-327 (1,994,696 rows, 0.185% fraud), validation steps 327-354 (221,632 rows,
0.122% fraud), test steps 354-743 (554,081 rows, 0.769% fraud).

**Selected model: `random_forest_undersampled`** on the test set (4,260 fraud cases):

| Metric | Value |
|---|---|
| AUPRC | 1.0000 |
| ROC-AUC | 1.0000 |
| Precision | 1.0000 |
| Recall | 0.9948 |
| F1 | 0.9974 |
| Threshold (tuned on validation) | 0.878 |
| Fraud caught / missed / false alarms | 4,238 / 22 / 0 |

**All runs** (sorted by validation AUPRC; other columns are test-set values):

| Run | Features | Val AUPRC | Test AUPRC | ROC-AUC | Precision | Recall | F1 | Train time |
|---|---|---|---|---|---|---|---|---|
| random_forest_undersampled | full | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9948 | 0.9974 | 7 s |
| xgboost_shallow | full | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9939 | 0.9969 | 25 s |
| xgboost_deep | full | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9930 | 0.9965 | 39 s |
| xgboost_shallow_no_balance_checks | ablation | 0.9721 | 0.9950 | 1.0000 | 0.9949 | 0.8678 | 0.9270 | 23 s |
| logreg_balanced | full | 0.9089 | 0.9846 | 0.9977 | 0.9785 | 0.9937 | 0.9860 | 4 s |

**Why are the scores near perfect?** The ablation run answers this. It is `xgboost_shallow` without the three
features that check whether sender and receiver balances add up. In PaySim the balances of fraudulent
transactions often don't add up, which is a property of the simulator. Without these features recall drops
from 99.4% to 86.8% (about 563 missed frauds in the test period instead of about 26). The model still learns
real signal from amounts, emptied accounts and transaction type, but most of the gap to a perfect score comes
from the balance quirk. Real MFS data would likely give results closer to the ablation.

<p float="left">
  <img src="screenshots/test_pr_curve.png" width="45%"/>
  <img src="screenshots/test_confusion_matrix.png" width="40%"/>
</p>

## 7. Prediction app (Streamlit + Docker)

`app/app.py` loads `models/best_model.joblib` through the shared prediction pipeline in `src/predict.py`.

- **Upload a file tab:** upload a CSV or Excel file with the columns above (extra columns are fine; if an
  `isFraud` column is present the app also reports how many known frauds were caught). Click
  **Use the sample file** to try `samples/sample_transactions.csv`. The results table shows each
  transaction's fraud probability, label and top risk indicators, suspicious rows highlighted, and can be
  downloaded as CSV.
- **Single transaction tab:** enter one transaction by hand and get the probability and its risk indicators.
- Risk indicators come from per-transaction feature contributions. For the random forest this is a path
  decomposition: each split along a row's path in each tree changes the fraud probability, and that change is
  credited to the split feature (contributions sum exactly to prediction minus base rate). XGBoost uses SHAP
  values (`pred_contribs`), logistic regression uses coefficient x scaled value.

```bash
docker build -t txnguard-app:1.0 .
docker run -p 8501:8501 txnguard-app:1.0
# open http://localhost:8501
```

The image contains only the app code, the trained model and the demo sample (see `.dockerignore`).

![Docker app running](screenshots/docker_app_running.png)
![Demo output](screenshots/demo_output.png)
![Single transaction](screenshots/single_transaction.png)

## 8. Course techniques used

| Technique | Where |
|---|---|
| Data preprocessing and feature engineering | `src/features.py` |
| Handling class imbalance (class weights, undersampling, `scale_pos_weight`) | `src/train.py`, `configs/config.yaml` |
| Classical ML models (logistic regression, random forest) | `src/train.py` |
| Gradient boosting (XGBoost) | `src/train.py` |
| Model comparison / hyperparameter variation across runs | `configs/config.yaml` (5 runs) |
| Ablation study (feature-set comparison) | `configs/config.yaml`, `src/features.py` (`FEATURE_SETS`) |
| Validation-based threshold tuning and model selection | `src/train.py`, `src/metrics_utils.py` |
| Evaluation for imbalanced data (AUPRC, ROC-AUC, precision/recall/F1, confusion matrix) | `src/metrics_utils.py`, `src/evaluate.py` |
| Explainability (per-prediction feature contributions) | `src/predict.py` |
| MLflow experiment tracking (params, metrics, curves, artifacts, models) | `src/train.py`, `mlruns/` |
| UI model serving with Streamlit | `app/app.py` |
| Dockerization | `Dockerfile`, `.dockerignore`, `requirements-app.txt` |
| Reproducible project structure, config-driven training, pinned dependencies | whole repo |

## 9. Repository structure

```
txnguard/
|-- README.md
|-- final_report.md
|-- SICIP_RedowanulAkbar_1000129290.pdf   # final report (PDF)
|-- requirements.txt          # full environment (training + app)
|-- requirements-app.txt      # minimal environment for the Docker app
|-- Dockerfile / .dockerignore / .gitignore
|-- configs/config.yaml       # data split, MLflow settings, the 5 runs
|-- src/
|   |-- data_download.py      # fetch PaySim from Kaggle into data/
|   |-- features.py           # loading, validation, feature engineering, time split
|   |-- metrics_utils.py      # metrics, threshold choice, plots
|   |-- train.py              # trains all runs with MLflow, saves best model
|   |-- evaluate.py           # test-set evaluation, run comparison, demo sample
|   `-- predict.py            # prediction pipeline (CLI + used by the app)
|-- app/app.py                # Streamlit UI
|-- notebooks/exploration.ipynb
|-- mlruns/                   # MLflow runs (committed)
|-- samples/sample_transactions.csv   # 30-row demo file for the app
|-- screenshots/              # MLflow, app and Docker screenshots + test-set plots
|-- models/best_model.joblib  # small final model (needed by docker build)
|-- data/.gitkeep             # data is downloaded here, not committed
`-- artifacts/.gitkeep        # evaluation outputs are written here
```

## 10. Limitations and future work

- **Synthetic data.** PaySim is simulated. Its fraud follows a fixed pattern (take over an account, transfer
  everything out, cash it out), so it is much easier to detect than real fraud. Very high scores here do not
  mean the model would work on real MFS data.
- **Balance-check features are strong, maybe too strong.** In PaySim, balances often don't add up for
  fraudulent transactions. The ablation run shows that without these features recall falls from 99.4% to
  86.8%, so the headline scores depend heavily on this simulator behaviour, which may not exist in real systems.
- **No customer history.** Each transaction is scored alone. Real systems use per-account behaviour
  (velocity, usual amounts, device, location), which PaySim's anonymised IDs barely support.
- **Rule for other types.** PAYMENT, CASH_IN and DEBIT always get probability 0 because no fraud of these
  types exists in the training data. A real deployment would need a model for them too.
- **Fixed threshold.** The threshold maximises F1; a real operator would pick it from the cost of a missed
  fraud versus the cost of reviewing a false alarm.
- **MLflow paths.** MLflow's file store saves absolute artifact paths in `meta.yaml`. Runs are fully visible
  in the UI after cloning, but opening artifacts may need the runs to be regenerated with `train.py`.
- **Future work:** per-account sequence features, cost-sensitive threshold selection, hyperparameter search
  with Optuna logged to MLflow, probability calibration, testing on a second dataset (e.g. the
  BankSim or IEEE-CIS data), and a FastAPI endpoint for batch scoring.

## 11. Final report

The final report is `SICIP_RedowanulAkbar_1000129290.pdf` (written in the SICIP report template), with a
Markdown version in `final_report.md`.
