"""Streamlit console for fraud scoring, cost-matrix evaluation, Redis inspection, and drift."""

from pathlib import Path
import json
import time
import urllib.error
import urllib.request
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

try:
    import shap
except (ImportError, ModuleNotFoundError):
    shap = None

# Page configuration
st.set_page_config(
    page_title="Fraud Detection & Feature Store Console",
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

BATCH_FEATURE_COLS = (
    "trans_count_7d",
    "trans_count_30d",
    "avg_amount_30d",
    "max_amount_30d",
    "distinct_addr_7d",
    "days_since_last_trans",
)

DEFAULT_COLD_START_FEATURES: dict[str, float] = {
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


@st.cache_resource
def load_ensemble_model() -> FraudModelEnsemble | None:
    """Load and cache the trained ensemble model."""
    if MODEL_PATH.is_file():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:
            st.error(f"Error loading model artifact at `{MODEL_PATH}`: {e}")
            return None
    return None


@st.cache_data
def load_evaluation_report() -> dict | None:
    """Load the evaluation report JSON."""
    if REPORT_JSON_PATH.is_file():
        try:
            with open(REPORT_JSON_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


@st.cache_data
def load_batch_features_df(parquet_path_str: str, mtime: float) -> pd.DataFrame:
    """Load and cache batch Parquet features keyed on file mtime."""
    _ = mtime
    return pd.read_parquet(parquet_path_str)


@st.cache_data
def load_drift_report_html(html_path_str: str, mtime: float) -> str:
    """Load and cache the Evidently HTML drift report keyed on file mtime."""
    _ = mtime
    with open(html_path_str, "r", encoding="utf-8") as f:
        return f.read()


@st.cache_data(ttl=30)
def get_card_historical_features(card_id_str: str) -> tuple[dict[str, float], dict[str, str | bool | None]]:
    """Look up card features from Redis and batch Parquet with explicit provenance metadata."""
    features = dict(DEFAULT_COLD_START_FEATURES)
    redis_hit = False
    parquet_hit = False
    redis_status = "empty"
    redis_error: str | None = None
    parquet_status = "missing"
    parquet_error: str | None = None

    # Check Redis for stream features
    try:
        r = get_redis_client()
        sdata = r.hgetall(format_card_stream_key(card_id_str))
        if sdata:
            for k in STREAM_FEATURE_NAMES:
                if k in sdata:
                    features[k] = float(sdata[k])
                    redis_hit = True
            redis_status = "ok" if redis_hit else "empty"
    except Exception as exc:
        redis_status = "error"
        redis_error = f"{type(exc).__name__}: {exc}"

    # Check the cached batch Parquet file for historical features
    parquet_path = Path(settings.batch_parquet_path)
    if parquet_path.is_file():
        try:
            df = load_batch_features_df(str(parquet_path), parquet_path.stat().st_mtime)
            matched = df[df["card_id"].astype(str) == str(card_id_str)]
            if not matched.empty:
                row = matched.iloc[0]
                for col in BATCH_FEATURE_COLS:
                    if col in row:
                        features[col] = float(row[col])
                parquet_hit = True
                parquet_status = "ok"
            else:
                parquet_status = "empty"
        except Exception as exc:
            parquet_status = "error"
            parquet_error = f"{type(exc).__name__}: {exc}"

    if redis_hit and parquet_hit:
        source_label = "Redis Stream + Batch Parquet"
    elif redis_hit:
        source_label = "Redis Stream"
    elif parquet_hit:
        source_label = "Batch Parquet (Offline)"
    else:
        source_label = "Cold-Start Baseline"

    meta: dict[str, str | bool | None] = {
        "found": redis_hit or parquet_hit,
        "source_label": source_label,
        "redis_status": redis_status,
        "redis_error": redis_error,
        "parquet_status": parquet_status,
        "parquet_error": parquet_error,
    }
    return features, meta


def _build_metrics_rows(metrics_dict: dict) -> list[dict[str, str | float]]:
    """Build display-only evaluation rows, skipping exact duplicate ensemble entries."""
    rows: list[dict[str, str | float]] = []
    optimal_entry = metrics_dict.get("ensemble_optimal")
    for model_name, m_data in metrics_dict.items():
        if not isinstance(m_data, dict) or "pr_auc" not in m_data:
            continue
        if model_name == "ensemble" and isinstance(optimal_entry, dict) and m_data == optimal_entry:
            continue
        label = model_name.replace("_", " ").upper()
        if model_name == "ensemble_optimal":
            label = "ENSEMBLE (OPTIMAL θ*)"
        elif model_name == "ensemble_default_05":
            label = "ENSEMBLE (FIXED 0.50)"
        rows.append({
            "Model Setup": label,
            "PR-AUC": round(float(m_data.get("pr_auc", 0.0)), 4),
            "ROC-AUC": round(float(m_data.get("roc_auc", 0.0)), 4),
            "F1-Score": round(float(m_data.get("f1_score", 0.0)), 4),
            "Decision Threshold": round(float(m_data.get("threshold", 0.5)), 2),
        })
    return rows


# Theme-adaptive high-contrast styling & tabular numerals
st.markdown("""
<style>
    [data-testid="stMetricValue"],
    .telemetry-readout {
        font-variant-numeric: tabular-nums;
    }
    .status-fraud,
    .status-approved {
        border-radius: 6px;
        padding: 12px 16px;
        color: #ffffff;
        font-weight: 700;
        text-align: left;
        font-size: 1.05rem;
        letter-spacing: 0.01em;
        margin-bottom: 10px;
    }
    .status-fraud {
        background-color: #991b1b;
        border: 1px solid #ef4444;
    }
    .status-approved {
        background-color: #14532d;
        border: 1px solid #22c55e;
    }
    .provenance-line {
        font-size: 0.85rem;
        color: var(--text-color);
        opacity: 0.85;
        margin-bottom: 8px;
    }
    @media (prefers-reduced-motion: reduce) {
        * {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("Fraud Detection & Feature Store Console")
st.caption("Simulate card transactions against Redis/Feast features, inspect cost-tuned ensemble metrics, and monitor feature drift.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Transaction Scoring",
    "Model Performance & Cost",
    "Redis Feature Inspector",
    "Feature Drift Report",
])

model_pipeline = load_ensemble_model()
eval_report = load_evaluation_report()

# Tab 1: Real-time scoring
with tab1:
    st.subheader("Real-Time Fraud Prediction & Threshold Inference")
    st.caption("Evaluate a simulated transaction using FastAPI `/predict` or the local XGBoost + LightGBM ensemble fallback.")

    col_input, col_result = st.columns([1, 1])

    with col_input:
        st.markdown("#### Transaction Parameters")
        card_id = st.text_input("Credit Card ID (card1)", value="11556", key="tab1_card_id")
        amount = st.number_input("Transaction Amount (USD)", min_value=1.0, max_value=50000.0, value=250.0, step=10.0, key="tab1_amount")

        btn_predict = st.button("Score Transaction", type="primary", use_container_width=True, key="tab1_score_btn")

        card_features, feature_meta = get_card_historical_features(card_id)
        st.caption(f"Feature source: **{feature_meta['source_label']}**")

        if feature_meta["redis_status"] == "error":
            st.caption(f"Redis unavailable (`{settings.redis_host}:{settings.redis_port}`): using offline/baseline stream defaults.")
        if feature_meta["parquet_status"] == "error":
            st.warning(f"Batch Parquet read error: {feature_meta['parquet_error']}")
        elif not feature_meta["found"] and feature_meta["redis_status"] != "error":
            st.caption("Card ID not found in Redis or offline Parquet store; using cold-start baseline values.")

        with st.expander("Historical & Stream Features", expanded=False):
            feature_rows = [
                {"Feature": k, "Value": round(float(v), 4)}
                for k, v in card_features.items()
            ]
            st.dataframe(pd.DataFrame(feature_rows), use_container_width=True, hide_index=True)

    with col_result:
        st.markdown("#### Decision & Risk Score")
        input_df: pd.DataFrame | None = None

        if btn_predict:
            api_host = "127.0.0.1" if settings.api_host in ("0.0.0.0", "localhost") else settings.api_host
            api_url = f"http://{api_host}:{settings.api_port}/predict"
            api_res = None
            api_err: str | None = None

            # Try the live FastAPI /predict endpoint first
            try:
                req_data = json.dumps({"card_id": str(card_id), "current_amount": float(amount)}).encode("utf-8")
                req = urllib.request.Request(api_url, data=req_data, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    if resp.status == 200:
                        api_res = json.loads(resp.read().decode("utf-8"))
            except urllib.error.URLError as exc:
                api_err = str(exc.reason)
            except Exception as exc:
                api_err = type(exc).__name__

            decision_str: str | None = None
            latency_label = "Inference Time"
            latency_ms = 0.0

            if api_res:
                fraud_score = float(api_res["fraud_score"])
                xgb_p = float(api_res.get("xgb_score", fraud_score))
                lgb_p = float(api_res.get("lgb_score", fraud_score))
                decision_th = float(api_res.get("decision_threshold", 0.5))
                is_fraud = api_res.get("is_fraud", 1) == 1
                raw_decision = str(api_res.get("decision", "APPROVED"))
                decision_str = raw_decision if not is_fraud else f"FRAUD ALERT — {raw_decision}"
                if not is_fraud and "APPROVED" in raw_decision:
                    decision_str = "APPROVED — LEGITIMATE"
                status_class = "status-fraud" if is_fraud else "status-approved"
                latency_ms = float(api_res.get("latency_ms", 0.0))
                latency_label = "API Inference"
                st.markdown(f'<div class="provenance-line">Source: <strong>FastAPI <code>/predict</code></strong> (HTTP 200)</div>', unsafe_allow_html=True)
                if model_pipeline is not None:
                    curr_features = dict(card_features)
                    if "features_used" in api_res:
                        curr_features.update(api_res["features_used"])
                    input_df = pd.DataFrame([curr_features])[model_pipeline.feature_names].fillna(0.0)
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

                infer_start = time.perf_counter()
                fraud_score = float(model_pipeline.predict_proba(input_df)[0, 1])
                xgb_p = float(model_pipeline.xgb_model.predict_proba(input_df)[0, 1])
                lgb_p = float(model_pipeline.lgb_model.predict_proba(input_df)[0, 1])
                latency_ms = (time.perf_counter() - infer_start) * 1000.0
                latency_label = "Local Inference"

                decision_th = float(getattr(model_pipeline, "optimal_threshold", 0.5))
                is_fraud = fraud_score >= decision_th
                decision_str = "FRAUD ALERT — REVIEW REQUIRED" if is_fraud else "APPROVED — LEGITIMATE"
                status_class = "status-fraud" if is_fraud else "status-approved"
                reason = f" ({api_err})" if api_err else ""
                st.markdown(f'<div class="provenance-line">Source: <strong>Local Model Pipeline</strong> — FastAPI offline{reason}</div>', unsafe_allow_html=True)
            else:
                st.error(
                    f"Scoring unavailable: FastAPI server at `{api_url}` is unreachable ({api_err or 'offline'}) "
                    f"and no trained model was found at `{MODEL_PATH}`. Start the FastAPI service or run `python -m src.ml.train`."
                )

            if decision_str:
                st.markdown(f'<div class="{status_class}">{decision_str}</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="telemetry-readout"><strong>Fraud Probability:</strong> <code>{fraud_score * 100:.2f}%</code> &nbsp;|&nbsp; '
                    f'<strong>Threshold (θ*):</strong> <code>{decision_th * 100:.2f}%</code> &nbsp;|&nbsp; '
                    f'<strong>{latency_label}:</strong> <code>{latency_ms:.2f} ms</code></div>',
                    unsafe_allow_html=True,
                )

                st.progress(min(max(fraud_score, 0.0), 1.0))

                m1, m2, m3 = st.columns(3)
                m1.metric("XGBoost", f"{xgb_p * 100:.1f}%")
                m2.metric("LightGBM", f"{lgb_p * 100:.1f}%")
                m3.metric("Ensemble", f"{fraud_score * 100:.1f}%")
        else:
            if model_pipeline is not None:
                th_preview = float(getattr(model_pipeline, "optimal_threshold", 0.5))
                st.info(
                    f"Ready to score. Adjust Card ID or Amount on the left and select **Score Transaction** "
                    f"(active threshold θ* = `{th_preview:.2f}`)."
                )
            else:
                st.warning(
                    f"No local model found at `{MODEL_PATH}`. FastAPI must be running on port `{settings.api_port}` "
                    "to score transactions, or run `python -m src.ml.train`."
                )

    st.markdown("---")
    st.subheader("Feature Explainability (SHAP)")

    if btn_predict and input_df is not None:
        if shap is not None and model_pipeline is not None:
            fig = None
            try:
                explainer = shap.TreeExplainer(model_pipeline.xgb_model)
                shap_values = explainer(input_df)
                fig, _ = plt.subplots(figsize=(8, 4))
                shap.plots.waterfall(shap_values[0], show=False)
                st.pyplot(fig)
                st.caption("Local XGBoost SHAP waterfall showing per-feature push from the base expected value.")
            except Exception as e:
                st.warning(f"Could not render local SHAP waterfall plot: {e}")
            finally:
                if fig is not None:
                    plt.close(fig)
        else:
            st.info(
                "Local SHAP waterfall requires the `shap` package (`pip install shap`), which is not installed in this environment. "
                "Pre-computed global SHAP attributions from training are available below."
            )
    else:
        st.caption("Score a transaction above to generate a per-transaction SHAP waterfall explanation.")

    beeswarm_path = Path(settings.dashboard_dir) / "shap_summary_beeswarm.png"
    bar_path = Path(settings.dashboard_dir) / "shap_feature_importance.png"
    if beeswarm_path.is_file() or bar_path.is_file():
        with st.expander("Global Model SHAP Feature Attributions (from explain.py)", expanded=False):
            c_shap1, c_shap2 = st.columns(2)
            if beeswarm_path.is_file():
                with c_shap1:
                    st.image(str(beeswarm_path), caption="Global SHAP Beeswarm Distribution", use_container_width=True)
            if bar_path.is_file():
                with c_shap2:
                    st.image(str(bar_path), caption="Global SHAP Feature Importance Ranking", use_container_width=True)

# Tab 2: Model metrics and cost curves
with tab2:
    st.subheader("Model Performance & Cost Matrix Optimization")
    st.caption("Validation evaluation metrics and financial loss minimization via Dynamic Decision Threshold Tuning.")

    if eval_report:
        th_tuning = eval_report.get("threshold_tuning", {})
        if th_tuning:
            st.markdown("#### Cost Matrix Optimization Summary")
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric(
                "Optimal Threshold (θ*)",
                f"{th_tuning.get('optimal_threshold', 0.5):.4f}",
                help="Decision threshold selected from validation tuning.",
            )
            kpi2.metric("Min Financial Loss", f"${th_tuning.get('min_cost', 0.0):,.2f}")
            kpi3.metric("Loss at Fixed 0.50", f"${th_tuning.get('cost_at_05', 0.0):,.2f}")
            kpi4.metric(
                "Financial Savings",
                f"${th_tuning.get('savings_amount', 0.0):,.2f}",
                f"-{th_tuning.get('savings_pct', 0.0):.2f}% loss",
                delta_color="inverse",
            )

        st.markdown("#### Model Evaluation Metrics Comparison")
        metrics_dict = eval_report.get("metrics", {})
        rows = _build_metrics_rows(metrics_dict)
        if rows:
            df_metrics = pd.DataFrame(rows)
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)
        else:
            st.info("No per-model metric entries found in the evaluation report.")

        # Saved evaluation plots
        cost_plot_path = Path(settings.model_dir) / "cost_vs_threshold.png"
        tradeoff_plot_path = Path(settings.model_dir) / "threshold_tradeoffs.png"

        c1, c2 = st.columns(2)
        if cost_plot_path.is_file():
            with c1:
                st.markdown("#### Financial Cost Curve vs Threshold")
                st.image(str(cost_plot_path), use_container_width=True)
        if tradeoff_plot_path.is_file():
            with c2:
                st.markdown("#### Metric Trade-offs vs Threshold")
                st.image(str(tradeoff_plot_path), use_container_width=True)
    else:
        st.warning(f"Evaluation report JSON not found at `{REPORT_JSON_PATH}`. Run `python -m src.ml.train` to generate it.")

# Tab 3: Redis inspector
with tab3:
    st.subheader("Redis Online Feature Store Inspector")
    st.caption(f"Inspect low-latency streaming feature hashes stored in Redis (`{settings.redis_host}:{settings.redis_port}`).")

    lookup_card = st.text_input("Card ID to Inspect", value="11556", key="tab3_lookup_card")
    if st.button("Query Redis Key", key="tab3_query_btn"):
        try:
            r = get_redis_client()
            r.ping()
            key_name = format_card_stream_key(lookup_card)
            data_hash = r.hgetall(key_name)
            if data_hash:
                st.success(f"Found Redis Key: `{key_name}`")
                st.json(data_hash)
            else:
                st.info(f"Key `{key_name}` is not populated in Redis yet. Run the streaming pipeline or Feast materialization.")
        except Exception as e:
            st.error(
                f"Could not connect to Redis at `{settings.redis_host}:{settings.redis_port}` ({e}). "
                "Verify the Redis container/service is running and `REDIS_HOST`/`REDIS_PORT` in `.env` are accurate."
            )
    else:
        st.caption("Enter a Card ID and select **Query Redis Key** to inspect online streaming features.")

# Tab 4: Evidently drift report
with tab4:
    st.subheader("Evidently Feature Drift & Quality Report")
    st.caption("Interactive Data Drift report generated by Evidently AI (`src/quality/feature_monitoring.py`).")

    if DRIFT_HTML_PATH.is_file():
        html_content = load_drift_report_html(str(DRIFT_HTML_PATH), DRIFT_HTML_PATH.stat().st_mtime)
        st.components.v1.html(html_content, height=800, scrolling=True)
    else:
        st.warning(f"Data Drift HTML report not found at `{DRIFT_HTML_PATH}`. Run `python -m src.quality.feature_monitoring` to generate it.")
