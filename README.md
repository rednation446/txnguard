# TxnGuard: Fraud Detection for Mobile Money Transactions

SICIP Machine Learning & Deep Learning final project, BRAC University
**Domain:** AI-powered fraud detection system
**Author:** Redowanul Akbar (1000129290)

TxnGuard is a machine learning system that detects fraudulent mobile money transactions. It is trained on
PaySim, a synthetic dataset modelled on real mobile financial service logs. Four classifiers that handle the
heavy class imbalance in different ways are compared, and every training run is tracked with MLflow. The best
model is served through a Dockerized Streamlit app. In the app you can upload a CSV/Excel file of transactions
(or type in a single transaction) and get back a fraud probability, a Normal/Suspicious label, and the top
risk indicators behind each prediction.

| | |
|---|---|
| **Input** | One or more transactions: `step, type, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest` |
| **Output** | Fraud probability (0-1), label (Normal / Suspicious), top 3 risk indicators per transaction |
| **Best model** | see [Results](#evaluation) |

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

Python 3.11 is recommended (3.10-3.12 work).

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

The decision threshold of each model is the one that maximises F1 on the validation set. The best model is
picked by **validation AUPRC** (area under the precision-recall curve), which is the standard metric when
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
![MLflow training curve](screenshots/training_result.png)

## 6. Evaluation

`python src/evaluate.py` scores the best model on the held-out test set and writes
`artifacts/metrics.json`, PR/ROC/confusion-matrix plots and `artifacts/run_comparison.csv`.

<!-- RESULTS_TABLE -->

## 7. Prediction app (Streamlit + Docker)

`app/app.py` loads `models/best_model.joblib` through the shared prediction pipeline in `src/predict.py`.

- **Upload a file tab:** upload a CSV or Excel file with the columns above (extra columns are fine; if an
  `isFraud` column is present the app also reports how many known frauds were caught). Click
  **Use the sample file** to try `samples/sample_transactions.csv`. The results table shows each
  transaction's fraud probability, label and top risk indicators, suspicious rows highlighted, and can be
  downloaded as CSV.
- **Single transaction tab:** enter one transaction by hand and get the probability and its risk indicators.
- Risk indicators come from per-transaction feature contributions (XGBoost SHAP values via
  `pred_contribs`, or coefficient x value for logistic regression).

```bash
docker build -t txnguard-app:1.0 .
docker run -p 8501:8501 txnguard-app:1.0
# open http://localhost:8501
```

The image contains only the app code, the trained model and the demo sample (see `.dockerignore`).

![Docker app running](screenshots/docker_app_running.png)
![Demo output](screenshots/demo_output.png)

## 8. Course techniques used

| Technique | Where |
|---|---|
| Data preprocessing and feature engineering | `src/features.py` |
| Handling class imbalance (class weights, undersampling, `scale_pos_weight`) | `src/train.py`, `configs/config.yaml` |
| Classical ML models (logistic regression, random forest) | `src/train.py` |
| Gradient boosting (XGBoost) | `src/train.py` |
| Model comparison / hyperparameter variation across runs | `configs/config.yaml` (4 runs) |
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
|-- configs/config.yaml       # data split, MLflow settings, the 4 runs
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
|-- screenshots/
|-- models/best_model.joblib  # small final model (needed by docker build)
|-- data/.gitkeep             # data is downloaded here, not committed
`-- artifacts/.gitkeep        # evaluation outputs are written here
```

## 10. Limitations and future work

- **Synthetic data.** PaySim is simulated. Its fraud follows a fixed pattern (take over an account, transfer
  everything out, cash it out), so it is much easier to detect than real fraud. Very high scores here do not
  mean the model would work on real MFS data.
- **Balance-error features are strong, maybe too strong.** In PaySim, receiver balances are often not updated
  for fraudulent transactions. The balance-error features exploit this simulator behaviour, which may not
  exist in real systems.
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
