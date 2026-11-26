"""TxnGuard Streamlit app: upload transactions (CSV/Excel) or enter one by hand,
and get a fraud probability, a Normal/Suspicious label and the top risk indicators.

Run locally:  streamlit run app/app.py
Run in Docker: see README.md
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.features import ALL_TYPES, RAW_COLUMNS
from src.predict import FraudPredictor, read_any

st.set_page_config(page_title="TxnGuard - Mobile Money Fraud Detection", layout="wide")


@st.cache_resource
def load_predictor():
    return FraudPredictor()


def style_results(df: pd.DataFrame):
    def color(row):
        css = ("background-color: #b42318; color: #ffffff; font-weight: 600"
               if row["prediction"] == "Suspicious" else "")
        return [css] * len(row)
    money = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    fmt = {c: "{:,.2f}" for c in money if c in df.columns}
    fmt["fraud_probability"] = "{:.4f}"
    return df.style.apply(color, axis=1).format(fmt)


st.title("TxnGuard: Fraud Detection for Mobile Money Transactions")
st.caption("Trained on PaySim, a synthetic dataset modelled on real mobile money logs.")

try:
    pred = load_predictor()
except FileNotFoundError as e:
    st.error(str(e)); st.stop()

with st.sidebar:
    st.header("Model")
    st.write(f"**Run:** {pred.run_name}")
    st.write(f"**Type:** {pred.model_type}")
    st.write(f"**Decision threshold:** {pred.threshold:.3f}")
    if pred.metrics:
        st.write("**Test-set metrics**")
        st.write(pd.DataFrame({
            "metric": ["AUPRC", "ROC-AUC", "Precision", "Recall", "F1"],
            "value": [round(pred.metrics.get(f"test_{k}", float("nan")), 4)
                      for k in ["auprc", "roc_auc", "precision", "recall", "f1"]],
        }).set_index("metric"))
    st.caption(f"MLflow run id: {pred.run_id}")
    st.markdown("---")
    st.markdown("Required columns: `" + "`, `".join(RAW_COLUMNS) + "`")

tab_upload, tab_single = st.tabs(["Upload a file", "Single transaction"])

with tab_upload:
    st.subheader("Upload a CSV or Excel file of transactions")
    up = st.file_uploader("Transaction file", type=["csv", "xlsx", "xls"])
    sample_path = ROOT / "samples" / "sample_transactions.csv"
    use_sample = False
    if sample_path.exists():
        c1, c2 = st.columns([1, 3])
        use_sample = c1.button("Use the sample file")
        c2.download_button("Download sample file", sample_path.read_bytes(), "sample_transactions.csv")

    df_in = None
    if up is not None:
        tmp = ROOT / "artifacts" / f"_upload{Path(up.name).suffix}"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(up.getvalue())
        df_in = read_any(tmp)
    elif use_sample:
        df_in = pd.read_csv(sample_path)

    if df_in is not None:
        try:
            res = pred.predict(df_in)
        except ValueError as e:
            st.error(f"Could not score this file: {e}")
        else:
            n_flag = int((res["prediction"] == "Suspicious").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions", f"{len(res):,}")
            m2.metric("Flagged suspicious", f"{n_flag:,}")
            m3.metric("Highest fraud probability", f"{res['fraud_probability'].max():.3f}")
            show = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
                    "newbalanceDest"] + (["isFraud"] if "isFraud" in res.columns else []) + \
                   ["fraud_probability", "prediction", "top_risk_indicators"]
            only_flagged = st.checkbox("Show only suspicious transactions")
            view = res[res["prediction"] == "Suspicious"] if only_flagged else res
            st.dataframe(style_results(view[show].sort_values("fraud_probability", ascending=False)),
                         use_container_width=True, hide_index=True)
            if "isFraud" in res.columns:
                caught = int(((res["prediction"] == "Suspicious") & (res["isFraud"] == 1)).sum())
                st.info(f"File contains labels: {caught} of {int(res['isFraud'].sum())} known fraud cases flagged, "
                        f"{n_flag - caught} false alarm(s).")
            st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode(),
                               "txnguard_predictions.csv", "text/csv")

with tab_single:
    st.subheader("Enter one transaction")
    with st.form("single"):
        c1, c2, c3 = st.columns(3)
        ttype = c1.selectbox("Type", ALL_TYPES, index=ALL_TYPES.index("TRANSFER"))
        amount = c2.number_input("Amount", min_value=0.0, value=181000.0, step=1000.0)
        step = c3.number_input("Step (hour of simulation, 1-744)", min_value=1, max_value=744, value=1)
        c4, c5 = st.columns(2)
        ob_o = c4.number_input("Sender balance before", min_value=0.0, value=181000.0, step=1000.0)
        nb_o = c5.number_input("Sender balance after", min_value=0.0, value=0.0, step=1000.0)
        c6, c7 = st.columns(2)
        ob_d = c6.number_input("Receiver balance before", min_value=0.0, value=0.0, step=1000.0)
        nb_d = c7.number_input("Receiver balance after", min_value=0.0, value=0.0, step=1000.0)
        go = st.form_submit_button("Check transaction")
    if go:
        row = pd.DataFrame([{"step": step, "type": ttype, "amount": amount, "oldbalanceOrg": ob_o,
                             "newbalanceOrig": nb_o, "oldbalanceDest": ob_d, "newbalanceDest": nb_d}])
        r = pred.predict(row).iloc[0]
        p = float(r["fraud_probability"])
        if r["prediction"] == "Suspicious":
            st.error(f"Suspicious: fraud probability {p:.3f} (threshold {pred.threshold:.3f})")
        else:
            st.success(f"Normal: fraud probability {p:.3f} (threshold {pred.threshold:.3f})")
        st.progress(min(max(p, 0.0), 1.0))
        st.write("**Top risk indicators:**")
        for reason in str(r["top_risk_indicators"]).split("; "):
            st.write(f"- {reason}")
