# TxnGuard: Fraud Detection for Mobile Money Transactions

SICIP Final Capstone Project, BRAC University  
**Redowanul Akbar**, Trainee ID 1000129290  
Submission date: 28 November 2026  
Repository: https://github.com/rednation446/txnguard

## 1. Introduction

### 1.1 Brief Introduction

This project falls under the AI-powered fraud detection domain. TxnGuard is a supervised machine learning system that flags fraudulent mobile money transactions. Mobile financial services such as bKash, Nagad and M-Pesa move large volumes of money through agents and phones, and account takeover fraud, where a criminal gains access to an account, transfers the balance out and cashes it out, is a common problem for these services.

The system is trained on PaySim, a synthetic dataset generated from real mobile money logs. Four classifiers with different ways of handling the heavy class imbalance are trained and compared, a fifth run tests how much the results depend on a quirk of the simulator, and every run is tracked in MLflow. The best model is served through a Streamlit web app packaged in Docker. A user uploads a CSV or Excel file of transactions, or types in a single transaction, and the app returns a fraud probability, a Normal or Suspicious label and the top risk indicators behind each prediction.

### 1.2 Problem Statement

Fraud makes up a tiny share of mobile money transactions (about 0.13% in PaySim), so a model can reach 99.9% accuracy by calling everything legitimate and still catch nothing. Manual review of every transaction is impossible at this volume. The problem is to rank transactions so that a small number of alerts captures most of the fraud.

- Input: one or more transactions with the type, amount, step (hour) and the sender and receiver balances before and after the transaction.
- Output: a fraud probability between 0 and 1, a Normal or Suspicious label based on a tuned threshold, and the three features that pushed the probability up the most.
- Users: fraud analysts and risk teams at a mobile financial service, who need a short, ranked list of transactions to review and a reason for each alert.
- Why it matters: missed fraud is a direct financial loss for customers and providers, and it erodes trust in mobile money, which many people in Bangladesh and other Global South countries depend on.

### 1.3 Objectives

1. Build a reproducible pipeline that downloads PaySim, engineers transaction features and uses a time-based train/validation/test split.
2. Train and compare at least four models that handle class imbalance in different ways, and select the best one on validation AUPRC.
3. Track every run with MLflow: parameters, metrics, training curves, plots and model files.
4. Serve the best model in a Streamlit app that accepts file uploads and single transactions and explains each prediction.
5. Package the app with Docker so that it runs with two commands from a fresh clone.

## 2. Dataset and Preparation

### 2.1 Dataset Description

- Name and source: PaySim, "Synthetic Financial Datasets For Fraud Detection", Kaggle (kaggle.com/datasets/ealaxi/paysim1), by Lopez-Rojas, Elmir and Axelsson (2016).
- Number of samples: 6,362,620 transactions over 744 hourly steps (30 simulated days).
- Classes: 2 (legitimate and fraud). There are 8,213 fraud cases, 0.129% of all rows.
- Input type: tabular. Columns are step, type (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER), amount, sender and receiver IDs, and sender and receiver balances before and after the transaction.
- Target variable: isFraud (0 or 1). The isFlaggedFraud column, an existing rule-based flag, is not used.

All fraud in PaySim occurs in TRANSFER and CASH_OUT transactions. These two types contain 2,770,409 rows, and the model is trained on them only.

### 2.2 Data Access

The script src/data_download.py downloads the dataset from Kaggle with the kagglehub library and copies the CSV to data/paysim.csv. It needs a Kaggle API token, given either as a kaggle.json file or as environment variables. The data/ folder is listed in .gitignore, so only the empty folder (with a .gitkeep file) and the download script are committed. The script also has a --synthetic option that writes a small fake file with the same columns, which is useful for checking that the code runs without downloading 470 MB.

### 2.3 Preprocessing

- Type filter: only TRANSFER and CASH_OUT rows go to the model. The other three types get a fraud probability of 0 from a rule in the prediction pipeline, since no fraud of these types exists in the data.
- Dropped columns: nameOrig and nameDest (account IDs) and isFlaggedFraud.
- Missing values: PaySim has none. The prediction pipeline still checks uploaded files for missing columns, non-numeric values and unknown transaction types and reports a clear error.
- Feature engineering: balance errors for sender (new + amount - old) and receiver (old + amount - new), a flag for a sender account emptied by the transaction, a flag for a receiver balance that is zero before and after, amount divided by the sender's balance, hour of day (step mod 24) and a TRANSFER indicator, plus the raw amount and four balances. That gives 12 features.
- Time-based split on step: the last 20% of transactions form the test set (steps 354-743), and the last 10% of the rest form the validation set (steps 327-354). Training uses steps 1-327. Train/validation/test sizes are 1,994,696 / 221,632 / 554,081 rows.
- Fraud rate per split: 0.185% (train), 0.122% (validation), 0.769% (test). The test rate is higher because legitimate volume drops in the last days of the simulation while fraud continues at a similar pace.
- Scaling: logistic regression gets a signed log1p transform and standardisation inside an sklearn Pipeline. Tree models use the raw features.

## 3. Methodology

### 3.1 Course Techniques Used

| Technique | Where used |
|---|---|
| MLflow experiment tracking (params, metrics, curves, artifacts, models) | src/train.py, mlruns/ |
| Dockerized prediction app | Dockerfile, .dockerignore, requirements-app.txt |
| Data preprocessing and feature engineering | src/features.py |
| Class imbalance handling: class weights, undersampling, scale_pos_weight | src/train.py, configs/config.yaml |
| Classical ML (logistic regression, random forest) and gradient boosting (XGBoost) | src/train.py |
| Hyperparameter variation across runs (tree depth, learning rate, rounds) | configs/config.yaml |
| Threshold tuning and model selection on a validation set | src/train.py, src/metrics_utils.py |
| Evaluation for imbalanced data: AUPRC, ROC-AUC, precision, recall, F1, confusion matrix | src/metrics_utils.py, src/evaluate.py |
| Explainability: per-prediction feature contributions | src/predict.py |
| UI model serving with Streamlit | app/app.py |
| Reproducible structure, config-driven runs, pinned dependencies | whole repository |

### 3.2 Model Architecture

The project uses classical machine learning on tabular data, so there is no pretrained backbone. Four models were trained:

| Run | Model and key hyperparameters | Imbalance handling |
|---|---|---|
| logreg_balanced | Logistic regression, L2, C = 1.0, lbfgs solver | class_weight = balanced |
| random_forest_undersampled | Random forest, 150 trees, max depth 10, min 5 samples per leaf | legit rows undersampled to 10%, class_weight = balanced_subsample |
| xgboost_shallow | XGBoost, 300 rounds, max depth 4, learning rate 0.1, subsample 0.8 | scale_pos_weight = #legit / #fraud |
| xgboost_deep | XGBoost, 400 rounds, max depth 8, learning rate 0.05, subsample 0.8 | scale_pos_weight = #legit / #fraud |
| xgboost_shallow_no_balance_checks (ablation) | Same as xgboost_shallow, but without the three balance-check features (9 features) | scale_pos_weight = #legit / #fraud |

All models minimise (weighted) binary cross-entropy, also called log loss. Logistic regression is fitted with L-BFGS. XGBoost uses gradient boosting with the histogram tree method. The random forest is fitted by bootstrap aggregation of decision trees. The ablation run is used only for analysis and is not a candidate for selection. The selected model is Random forest (undersampled).

### 3.3 Training Strategy

Each run is defined in configs/config.yaml, and the training script trains all of them in one go, each as a separate MLflow run. The training data is the earliest 72% of TRANSFER and CASH_OUT transactions. Validation (the next 8%) is used for two things: choosing each model's decision threshold (the one that maximises F1) and choosing the best model (highest validation AUPRC, with validation F1 as the tie-breaker). XGBoost also reports validation AUPRC and log loss after every boosting round, which is logged as a training curve. The test set (the latest 20%) is not used for any choice and only reports final performance.

AUPRC was chosen as the selection metric because it measures how well the model ranks the rare fraud cases above legitimate ones and is not inflated by the large number of easy negatives, unlike accuracy and, to a lesser degree, ROC-AUC. The best model is saved with its threshold and feature list to models/best_model.joblib and tagged best_model = true in MLflow.

## 4. Experiments and Results

### 4.1 MLflow Tracking

All runs are logged to the MLflow experiment txnguard-fraud-detection, stored in the mlruns/ folder that is committed to the repository. 5 runs were logged.

- Parameters: model type, all hyperparameters, undersampling fraction, number of features, split sizes, step ranges and fraud rate of each split.
- Metrics: validation and test AUPRC, ROC-AUC, precision, recall, F1, TP/FP/FN/TN counts, decision threshold and training time. XGBoost runs also log curve_val_aucpr and curve_val_logloss for every boosting round.
- Artifacts: test PR curve, ROC curve, confusion matrix, feature importance plot, metrics.json, a copy of the config file and the model in the MLflow sklearn format with an input signature and example.
- Best run: random_forest_undersampled. Three full-feature tree models reached a validation AUPRC of 1.0000 (rounded to four decimals); the random forest had the highest validation AUPRC and F1, and it also trained in seconds because of undersampling.

![Figure 1. MLflow experiment page with the five training runs and their logged metrics.](screenshots/mlflow_runs.png)
*Figure 1. MLflow experiment page with the five training runs and their logged metrics.*

![Figure 2. Training curves of the xgboost_deep run in MLflow: validation AUPRC and log loss per boosting round.](screenshots/training_results.png)
*Figure 2. Training curves of the xgboost_deep run in MLflow: validation AUPRC and log loss per boosting round.*

### 4.2 Evaluation Results

Results of the selected model (Random forest (undersampled)) on the held-out test set of 554,081 transactions, which contains 4,260 fraud cases:

| Metric | Value |
|---|---|
| AUPRC (average precision) | 1.0000 |
| ROC-AUC | 1.0000 |
| Precision (at threshold) | 1.0000 |
| Recall (at threshold) | 0.9948 |
| F1 score | 0.9974 |
| Decision threshold | 0.878 |
| Fraud caught / missed / false alarms | 4,238 / 22 / 0 |

Comparison of all runs, sorted by validation AUPRC (used for selection). The other columns are test-set values; precision, recall and F1 use each model's own threshold:

| Model | Val AUPRC | Test AUPRC | ROC-AUC | Prec. | Recall | F1 |
|---|---|---|---|---|---|---|
| Random forest (undersampled) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9948 | 0.9974 |
| XGBoost (shallow) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9939 | 0.9969 |
| XGBoost (deep) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9930 | 0.9965 |
| xgboost_shallow_no_balance_checks | 0.9721 | 0.9950 | 1.0000 | 0.9949 | 0.8678 | 0.9270 |
| Logistic regression (balanced) | 0.9089 | 0.9846 | 0.9977 | 0.9785 | 0.9937 | 0.9860 |

The selected model caught 4,238 of 4,260 fraud cases in the test period (99.5%) while raising 0 false alarms among 549,821 legitimate transactions. In practice this means an analyst would review 4,238 alerts, of which 100.0% are real fraud. The logistic regression baseline reached a test AUPRC of 0.9846, so the tree models capture interactions between the balance features that a linear model misses. The test period has a higher fraud rate than the training period, and the model still held up, which suggests it did not simply learn a base rate.

These scores are much higher than what is reported for real fraud data, so the ablation run was added to find out why. It is identical to XGBoost (shallow) except that the three balance-check features are removed. These features test whether the sender and receiver balances add up, and in PaySim the balances of fraudulent transactions often do not, because of how the simulator records them.

| Run | Features | Val AUPRC | Test recall | Test F1 |
|---|---|---|---|---|
| XGBoost (shallow) | all 12 | 1.0000 | 0.9939 | 0.9969 |
| XGBoost (shallow), ablation | 9 (no balance checks) | 0.9721 | 0.8678 | 0.9270 |

Without the balance checks, recall falls from 99.4% to 86.8%: the model misses about 563 fraud cases in the test period instead of about 26. The model is still strong, since amount, the sender's account being emptied and the transaction type carry real signal, but the step from roughly 0.93 to 0.997 F1 comes from the balance quirk. A model trained on real MFS data should be expected to perform closer to the ablation than to the headline numbers.

![Figure 3. Precision-recall curve of the selected model on the test set.](screenshots/test_pr_curve.png)
*Figure 3. Precision-recall curve of the selected model on the test set.*

![Figure 4. Confusion matrix of the selected model on the test set.](screenshots/test_confusion_matrix.png)
*Figure 4. Confusion matrix of the selected model on the test set.*

## 5. Prediction App and Docker

### 5.1 Prediction Pipeline

The prediction pipeline is the FraudPredictor class in src/predict.py. The Streamlit app and the command-line script both use it.

1. The user uploads a CSV or Excel file of transactions (or enters one transaction in a form). The required columns are step, type, amount and the four balance columns; extra columns are kept.
2. The input is validated: missing columns, non-numeric values and unknown transaction types produce an error message instead of a crash.
3. TRANSFER and CASH_OUT rows go through the same build_features function used in training. Other types get probability 0 with the note that this type never appears in fraud cases.
4. The model outputs a fraud probability. Rows at or above the tuned threshold are labelled Suspicious.
5. For each row, per-feature contributions are computed and the top three positive ones are shown in plain language, for example "Sender balance does not add up". For the selected random forest this is a path decomposition: following the row down each tree, every split changes the predicted fraud probability, and the change is credited to the feature used in that split. Averaged over all trees, the contributions add up exactly to the prediction minus the base rate. For XGBoost the pipeline uses SHAP values (pred_contribs), and for logistic regression coefficient times scaled value.

### 5.2 Prediction UI

The UI is built with Streamlit (app/app.py) and has two tabs. The Upload a file tab accepts CSV or Excel files and has a button to load a 30-row sample file. It shows summary counts, a table sorted by fraud probability with suspicious rows highlighted, an option to show only suspicious rows and a download button for the predictions. If the file has an isFraud column, the app also reports how many known fraud cases were caught. The Single transaction tab is a form for one transaction and shows the probability, the label and the risk indicators. The sidebar shows the model name, threshold, test metrics and MLflow run ID.

![Figure 5. Upload tab: predictions for the 30-row sample file. All 8 known fraud cases are flagged (red) and none of the 22 legitimate ones.](screenshots/demo_output.png)
*Figure 5. Upload tab: predictions for the 30-row sample file. All 8 known fraud cases are flagged (red) and none of the 22 legitimate ones.*

![Figure 6. Single transaction tab: a TRANSFER that empties the sender's account is flagged with its top risk indicators.](screenshots/single_transaction.png)
*Figure 6. Single transaction tab: a TRANSFER that empties the sender's account is flagged with its top risk indicators.*

### 5.3 Docker Serving

The repository contains a Dockerfile based on python:3.11-slim. It installs only the app dependencies (requirements-app.txt, with the same pinned versions as training so the saved model loads correctly) and copies the prediction code, the trained model and the sample file. Data, MLflow runs and notebooks are excluded through .dockerignore. The container starts Streamlit on port 8501 and has a health check. The README gives the docker build and docker run commands.

![Figure 7. The prediction app served from the Docker container (left: docker run output, right: the app at localhost:8501).](screenshots/docker_app_running.png)
*Figure 7. The prediction app served from the Docker container (left: docker run output, right: the app at localhost:8501).*

## 6. Repository and Reproducibility

### 6.1 Repository Structure

| Item | Contents |
|---|---|
| README.md, final_report.md, SICIP PDF | documentation and this report |
| requirements.txt, requirements-app.txt | pinned dependencies for training and for the app |
| .gitignore, .dockerignore, Dockerfile | git and Docker configuration |
| configs/config.yaml | data split, MLflow settings and the five runs |
| src/ | data_download, features, metrics_utils, train, evaluate, predict |
| app/app.py | Streamlit prediction UI |
| notebooks/exploration.ipynb | exploratory analysis of PaySim |
| mlruns/ | MLflow runs (committed) |
| screenshots/ | MLflow runs, training curves, Docker app, upload output, single transaction |
| models/ | best_model.joblib (small, needed by the Docker build) |
| samples/ | 30-row demo file for the app |
| data/, artifacts/ | empty folders with .gitkeep; filled locally by the scripts |

### 6.2 GitHub Rules

The .gitignore excludes the downloaded data (data/*), evaluation outputs (artifacts/*), virtual environments, Python caches, notebook checkpoints and kaggle.json. The Kaggle key is read from an environment variable or the user's home folder and is never stored in the repository. The only model file committed is the final model, which is small. The mlruns/ folder is not ignored, so the full MLflow history is available to reviewers.

### 6.3 Reproducibility

A reviewer can reproduce the work from a fresh clone in this order:

1. Create a Python 3.10-3.12 virtual environment (3.10 was used here) and install requirements.txt.
2. Add a Kaggle API token and run the data download script, which saves PaySim to data/.
3. Run the training script with the config file. It trains all five runs and logs them to MLflow.
4. Open the MLflow UI on the mlruns/ folder to inspect the runs.
5. Run the evaluation script to produce test metrics, plots, the run comparison and the sample file.
6. Build and run the Docker image and open the app in a browser.

Random seeds are fixed in the config, dependency versions are pinned and the split is deterministic, so the results should be reproducible up to small differences from multithreading in XGBoost.

## 7. Limitations and Future Work

### 7.1 Limitations

- Synthetic data: PaySim is simulated. Its fraud follows one fixed pattern (take over an account, transfer the balance out, cash it out), which is much easier to detect than real fraud. High scores here do not show that the model would work on real MFS data.
- Simulator artefacts: for many fraudulent transactions PaySim's balances do not add up. The balance-check features pick this up, and the ablation in Section 4.2 shows they account for most of the gap between about 0.93 and 0.997 F1. A real system may not have this signal.
- No customer history: each transaction is scored on its own. Real fraud systems use per-account behaviour such as transaction velocity, usual amounts, device and location.
- Rule for other types: PAYMENT, CASH_IN and DEBIT always get probability 0 because no fraud of these types is in the data.
- Fixed threshold: the threshold maximises F1 and does not account for the real cost of a missed fraud versus a false alarm.
- Class imbalance and distribution shift: the fraud rate in the test period differs from the training period, so metrics may change on other time windows.

### 7.2 Future Improvements

- Add per-account features (number and total value of recent transactions, time since last transaction) and try sequence models.
- Choose the threshold from a cost matrix that the fraud team agrees on.
- Run a systematic hyperparameter search (for example with Optuna) and log every trial to MLflow.
- Calibrate probabilities so that a score of 0.8 means roughly an 80% chance of fraud.
- Test on a second dataset, such as BankSim or IEEE-CIS, and ideally on anonymised data from a real MFS provider.
- Add a FastAPI endpoint for batch scoring and monitoring of model drift.

## 8. Conclusion

TxnGuard addresses fraud detection in mobile money transactions, where fraud is rare and manual review of everything is not possible. Using PaySim, four models with different imbalance strategies were trained, tracked in MLflow and compared on a time-based split. Random forest (undersampled) was selected on validation AUPRC and reached a test AUPRC of 1.0000, catching 99.5% of fraud at a precision of 100.0%. The Dockerized Streamlit app shows the full pipeline working: a user uploads transactions and gets a probability, a label and the reasons behind each alert. An ablation run showed that removing three balance-check features lowers recall from about 99% to about 87%, so a large part of the near-perfect score comes from how PaySim records balances.

The main lessons were that accuracy is the wrong metric for rare-event problems, that the split should respect time so the test set looks like the future, and that very high scores on synthetic data should be read with care, since the model may be learning how the simulator works rather than how fraud works. Keeping training, MLflow tracking and serving in one configurable, version-pinned repository also made it straightforward to retrain and redeploy.
