from pathlib import Path
import json
import time
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
try:
    import shap
except (ImportError, ModuleNotFoundError):
    shap = None

# Page Configuration
st.set_page_config(
    page_title="Real-Time Feature Store & Fraud Detection AI Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.config import settings
from src.ml.ensemble import FraudModelEnsemble, derive_transaction_features
from src.utils.redis_client import get_redis_client, format_card_stream_key
from src.api.main import STREAM_FEATURE_NAMES

MODEL_PATH = Path(settings.model_artifact_path)
REPORT_JSON_PATH = Path(settings.report_json_path)
DRIFT_HTML_PATH = Path(settings.dashboard_dir) / "feature_drift_report.html"


@st.cache_resource
def load_ensemble_model() -> FraudModelEnsemble | None:
    """Loads and caches trained Model Ensemble pipeline."""
    if MODEL_PATH.is_file():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    return None


@st.cache_data
def load_evaluation_report() -> dict | None:
    """Loads model evaluation metrics JSON."""
    if REPORT_JSON_PATH.is_file():
        try:
            with open(REPORT_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

@st.cache_data
def get_card_historical_features(card_id_str: str) -> tuple[dict[str, float], bool]:
    """Lookup real features from batch_features.parquet & Redis or return cold-start baseline."""
    features = {
        "trans_count_1m": 1.0,
        "trans_count_5m": 1.0,
        "trans_count_1h": 1.0,
        "total_amount_1h": 100.0,
        "avg_amount_1h": 100.0,
        "avg_amount_24h": 100.0,
        "stddev_amount_24h": 0.0,
        "max_amount_24h": 100.0,
        "trans_count_7d": 1.0,
        "trans_count_30d": 1.0,
        "avg_amount_30d": 100.0,
        "max_amount_30d": 200.0,
        "distinct_addr_7d": 1.0,
        "days_since_last_trans": 0.0,
    }
    found = False

    # Lookup Redis stream features
    try:
        r = get_redis_client()
        sdata = r.hgetall(format_card_stream_key(card_id_str))
        if sdata:
            for k in STREAM_FEATURE_NAMES:
                if k in sdata:
                    features[k] = float(sdata[k])
                    found = True
    except Exception:
        pass

    # Lookup Batch Parquet features
    parquet_path = Path(settings.batch_parquet_path)
    if parquet_path.is_file():
        try:
            df = pd.read_parquet(parquet_path)
            matched = df[df["card_id"].astype(str) == str(card_id_str)]
            if not matched.empty:
                row = matched.iloc[0]
                for col in ["trans_count_7d", "trans_count_30d", "avg_amount_30d", "max_amount_30d", "distinct_addr_7d", "days_since_last_trans"]:
                    if col in row:
                        features[col] = float(row[col])
                found = True
        except Exception:
            pass

    return features, found

# Custom Glassmorphic Dark Styling
st.markdown("""
<style>
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 16px;
        backdrop-filter: blur(8px);
        margin-bottom: 12px;
    }
    .status-fraud {
        background: linear-gradient(135deg, rgba(255, 23, 68, 0.2), rgba(213, 0, 0, 0.4));
        border: 1px solid #ff1744;
        border-radius: 8px;
        padding: 12px;
        color: #ff5252;
        font-weight: bold;
        text-align: center;
        font-size: 1.2rem;
    }
    .status-approved {
        background: linear-gradient(135deg, rgba(0, 230, 118, 0.2), rgba(0, 200, 83, 0.4));
        border: 1px solid #00e676;
        border-radius: 8px;
        padding: 12px;
        color: #69f0ae;
        font-weight: bold;
        text-align: center;
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.title("💳 Real-Time Fraud Detection & Feature Store AI Platform")
st.markdown("Enterprise MLOps Platform with Dual-Path Feature Ingestion, Model Ensemble (XGBoost + LightGBM), and Dynamic Decision Threshold Tuning.")

tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ Real-Time Model Serving (< 5ms SLA)",
    "📊 Model Performance & Cost Optimization",
    "🏪 Redis Feature Store Inspector",
    "🛡️ Evidently AI Data Drift Report"
])

model_pipeline = load_ensemble_model()
eval_report = load_evaluation_report()

# Tab 1: Real-Time Model Serving Simulator
with tab1:
    st.subheader("⚡ Low-Latency Fraud Prediction & Dynamic Threshold Inference")
    st.write("Simulate real-time transactions by querying online features from Redis/Feast and evaluating risk against the Cost-Optimal Decision Threshold.")

    col_input, col_result = st.columns([1, 1])

    with col_input:
        st.markdown("### 📝 Transaction Simulation Parameters")
        card_id = st.text_input("Credit Card ID (card1)", value="11556")
        amount = st.number_input("Transaction Amount ($ USD)", min_value=1.0, max_value=50000.0, value=250.0, step=10.0)
        
        card_features, is_found = get_card_historical_features(card_id)
        
        with st.expander("🔍 Online Historical Features (from Feast/Redis)", expanded=True):
            if not is_found:
                st.caption("ℹ️ Card not found in offline store. Using cold-start baseline features.")
            st.json(card_features)

        btn_predict = st.button("🚀 Score Transaction (Inference SLA < 5ms)", type="primary", use_container_width=True)

    with col_result:
        st.markdown("### 🎯 Decision & Risk Scoring Result")
        if btn_predict:
            start_t = time.perf_counter()
            api_url = f"http://localhost:{settings.api_port}/predict"
            api_res = None

            # Try calling live FastAPI Serving REST API first
            try:
                import json
                import urllib.request
                req_data = json.dumps({"card_id": str(card_id), "current_amount": float(amount)}).encode("utf-8")
                req = urllib.request.Request(api_url, data=req_data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=1) as resp:
                    if resp.status == 200:
                        api_res = json.loads(resp.read().decode("utf-8"))
            except Exception:
                pass

            if api_res:
                fraud_score = float(api_res["fraud_score"])
                xgb_p = float(api_res.get("xgb_score", fraud_score))
                lgb_p = float(api_res.get("lgb_score", fraud_score))
                decision_th = float(api_res.get("decision_threshold", 0.5))
                is_fraud = api_res.get("is_fraud", 1) == 1
                decision_str = api_res.get("decision", "APPROVED")
                status_class = "status-fraud" if is_fraud else "status-approved"
                latency_ms = float(api_res.get("latency_ms", (time.perf_counter() - start_t) * 1000.0))
                st.caption("⚡ Phục vụ qua live FastAPI `/predict` endpoint (HTTP 200)")
                if model_pipeline is not None:
                    curr_features = dict(card_features)
                    if "features_used" in api_res:
                        curr_features.update(api_res["features_used"])
                    input_df = pd.DataFrame([curr_features])[model_pipeline.feature_names].fillna(0.0)
                else:
                    input_df = None
            elif model_pipeline is not None:
                curr_amount = float(amount)
                avg_30d = float(card_features.get("avg_amount_30d", curr_amount))
                max_30d = float(card_features.get("max_amount_30d", curr_amount))

                online_features = dict(card_features)
                online_features["TransactionAmt"] = curr_amount
                online_features["amount_ratio_30d"], online_features["is_amount_gt_30d_max"] = derive_transaction_features(
                    curr_amount, avg_30d, max_30d
                )

                feature_cols = model_pipeline.feature_names
                input_df = pd.DataFrame([online_features])[feature_cols].fillna(0.0)

                fraud_score = float(model_pipeline.predict_proba(input_df)[0, 1])
                xgb_p = float(model_pipeline.xgb_model.predict_proba(input_df)[0, 1])
                lgb_p = float(model_pipeline.lgb_model.predict_proba(input_df)[0, 1])
                latency_ms = (time.perf_counter() - start_t) * 1000.0

                decision_th = float(getattr(model_pipeline, "optimal_threshold", 0.5))
                is_fraud = fraud_score >= decision_th
                decision_str = "🚨 ALERT: FRAUD DETECTED" if is_fraud else "✅ APPROVED (LEGITIMATE)"
                status_class = "status-fraud" if is_fraud else "status-approved"
                st.caption("ℹ️ Phục vụ qua local Model Pipeline (FastAPI offline)")
            else:
                st.error("Model chưa được huấn luyện và FastAPI server chưa chạy! Hãy chạy `python -m src.ml.train` trước.")
                decision_str = None
                input_df = None

            if decision_str:
                st.markdown(f'<div class="{status_class}">{decision_str}</div>', unsafe_allow_html=True)
                st.markdown(f"**Fraud Risk Score:** `{fraud_score * 100:.2f}%` | **Cost-Optimal Threshold (θ):** `{decision_th * 100:.2f}%` | **SLA Latency:** `{latency_ms:.2f} ms`")

                st.progress(min(max(fraud_score, 0.0), 1.0))

                m1, m2, m3 = st.columns(3)
                m1.metric("XGBoost Score", f"{xgb_p * 100:.1f}%")
                m2.metric("LightGBM Score", f"{lgb_p * 100:.1f}%")
                m3.metric("Ensemble Score", f"{fraud_score * 100:.1f}%")

    st.markdown("---")
    st.subheader("🔍 SHAP Feature Explainability Analysis")
    st.write("Understand **WHY** the model assigned this prediction score by inspecting feature contribution values.")

    if model_pipeline and btn_predict and input_df is not None and shap is not None:
        try:
            explainer = shap.TreeExplainer(model_pipeline.xgb_model)
            shap_values = explainer(input_df)

            fig, ax = plt.subplots(figsize=(8, 4))
            shap.plots.waterfall(shap_values[0], show=False)
            st.pyplot(fig)
        except Exception as e:
            st.info(f"SHAP Waterfall plot feature attribution notice: {e}")

    beeswarm_path = Path(settings.dashboard_dir) / "shap_summary_beeswarm.png"
    bar_path = Path(settings.dashboard_dir) / "shap_feature_importance.png"
    if beeswarm_path.is_file() or bar_path.is_file():
        with st.expander("🌐 Global Model SHAP Feature Attributions (from explain.py)", expanded=False):
            c_shap1, c_shap2 = st.columns(2)
            if beeswarm_path.is_file():
                with c_shap1:
                    st.image(str(beeswarm_path), caption="Global SHAP Beeswarm Distribution", use_container_width=True)
            if bar_path.is_file():
                with c_shap2:
                    st.image(str(bar_path), caption="Global SHAP Feature Importance Ranking", use_container_width=True)

# Tab 2: Model Performance & Cost Optimization Benchmark
with tab2:
    st.subheader("📊 Model Performance & Financial Cost Matrix Optimization")
    st.write("Comparative evaluation metrics and business cost minimization analysis using Dynamic Decision Threshold Tuning.")

    if eval_report:
        th_tuning = eval_report.get("threshold_tuning", {})
        if th_tuning:
            st.markdown("### 💰 Financial Cost Matrix Optimization Summary")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Optimal Threshold (θ*)", f"{th_tuning.get('optimal_threshold', 0.5):.4f}", "Cost-Tuned")
            kpi2.metric("Min Financial Loss ($)", f"${th_tuning.get('min_cost', 0.0):,.2f}")
            kpi3.metric("Loss @ Fixed 0.50 ($)", f"${th_tuning.get('cost_at_05', 0.0):,.2f}")
            kpi4.metric("Financial Savings", f"${th_tuning.get('savings_amount', 0.0):,.2f}", f"-{th_tuning.get('savings_pct', 0.0):.2f}% Loss")

        st.markdown("### 📈 Model Evaluation Metrics Comparison")
        metrics_dict = eval_report.get("metrics", {})
        rows = []
        for model_name, m_data in metrics_dict.items():
            if isinstance(m_data, dict) and "pr_auc" in m_data:
                rows.append({
                    "Model Setup": model_name.replace("_", " ").upper(),
                    "PR-AUC (Precision-Recall AUC)": m_data.get("pr_auc"),
                    "ROC-AUC Score": m_data.get("roc_auc"),
                    "F1-Score": m_data.get("f1_score"),
                    "Decision Threshold": m_data.get("threshold", 0.5)
                })
        df_metrics = pd.DataFrame(rows)
        st.dataframe(df_metrics, use_container_width=True)

        # Visualizations from models directory
        cost_plot_path = Path(settings.model_dir) / "cost_vs_threshold.png"
        tradeoff_plot_path = Path(settings.model_dir) / "threshold_tradeoffs.png"

        c1, c2 = st.columns(2)
        if cost_plot_path.is_file():
            with c1:
                st.markdown("#### 📉 Financial Cost Curve vs Threshold")
                st.image(str(cost_plot_path), use_container_width=True)
        if tradeoff_plot_path.is_file():
            with c2:
                st.markdown("#### 🎯 Metric Trade-offs vs Threshold")
                st.image(str(tradeoff_plot_path), use_container_width=True)
    else:
        st.warning(f"⚠️ Evaluation report JSON not found at `{REPORT_JSON_PATH}`. Run `python src/ml/train.py` to generate.")

# Tab 3: Redis Feature Store Inspector
with tab3:
    st.subheader("🏪 Redis Online Feature Store Inspector")
    st.write("Inspect low-latency feature vectors stored in Redis Online Store.")

    lookup_card = st.text_input("Enter Card ID to Inspect", value="11556")
    if st.button("🔍 Search Redis Keys"):
        try:
            r = get_redis_client()
            r.ping()
            key_name = format_card_stream_key(lookup_card)
            data_hash = r.hgetall(key_name)
            if data_hash:
                st.success(f"Found Redis Key: `{key_name}`")
                st.json(data_hash)
            else:
                st.info(f"Key `{key_name}` not populated yet in Redis. Connect live stream engine or run Feast materialization.")
        except Exception as e:
            st.error(f"Redis Connection Error: {e}")

# Tab 4: Evidently AI Data Drift Report
with tab4:
    st.subheader("🛡️ Evidently AI Feature Drift & Quality Report")
    st.write("Embedded interactive Data Drift report generated by Evidently AI engine.")

    if DRIFT_HTML_PATH.is_file():
        with open(DRIFT_HTML_PATH, "r", encoding="utf-8") as f:
            html_content = f.read()
        st.components.v1.html(html_content, height=800, scrolling=True)
    else:
        st.warning(f"⚠️ Data Drift HTML Report not found at `{DRIFT_HTML_PATH}`. Run `python src/quality/feature_monitoring.py` to generate.")
