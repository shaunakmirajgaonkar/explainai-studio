"""
ExplainAI Studio — Dashboard
A vivid, professional Streamlit UI for the local explainable AI
platform. Talks only to the local FastAPI backend — no cloud services.
"""
import os

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="ExplainAI Studio", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    .main { background: linear-gradient(180deg, #f6f7fc 0%, #eef0fb 100%); }
    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #ec4899 100%);
        border-radius: 18px; padding: 28px 32px; margin-bottom: 22px; color: white;
    }
    .hero h1 { margin: 0; font-size: 32px; }
    .hero p { margin: 6px 0 0 0; opacity: 0.94; font-size: 15px; }
    .card {
        background: white; border-radius: 16px; padding: 22px 24px;
        box-shadow: 0 3px 14px rgba(30,40,80,0.07); margin-bottom: 16px;
        border: 1px solid #f0f1f7;
    }
    .metric-tile { border-radius: 14px; padding: 18px 20px; color: white; margin-bottom: 10px; }
    .metric-tile h4 { margin: 0; font-size: 12px; text-transform: uppercase;
        letter-spacing: .06em; opacity: 0.92; font-weight: 700;}
    .metric-tile .val { font-size: 27px; font-weight: 800; margin-top: 3px;}
    .tile-indigo { background: linear-gradient(135deg, #4f46e5, #818cf8); }
    .tile-violet { background: linear-gradient(135deg, #7c3aed, #a78bfa); }
    .tile-pink { background: linear-gradient(135deg, #ec4899, #f9a8d4); }
    .tile-teal { background: linear-gradient(135deg, #14b8a6, #5eead4); }
    .tile-amber { background: linear-gradient(135deg, #f59e0b, #fcd34d); }
    .verdict-pass { background:#dcfce7; color:#15803d; padding:6px 16px; border-radius:999px; font-weight:700; }
    .verdict-warn { background:#fef3c7; color:#b45309; padding:6px 16px; border-radius:999px; font-weight:700; }
    .verdict-fail { background:#fee2e2; color:#b91c1c; padding:6px 16px; border-radius:999px; font-weight:700; }
    h2, h3 { color: #1e1b3a; }
</style>
""", unsafe_allow_html=True)


def api(method, path, **kwargs):
    try:
        r = requests.request(method, f"{BACKEND_URL}{path}", timeout=120, **kwargs)
        if r.status_code >= 400:
            st.error(f"API error ({r.status_code}): {r.json().get('detail', r.text)}")
            return None
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error(f"⚠️ Cannot reach backend at {BACKEND_URL}. Start it with `uvicorn app.main:app`.")
        return None


st.markdown("""
<div class="hero">
  <h1>🔍 ExplainAI Studio</h1>
  <p>Understand, validate, and trust your machine learning models — SHAP, LIME, counterfactuals,
  fairness audits, and drift detection, entirely local.</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigate",
    ["📁 Data & Model Training", "🌐 Global Feature Importance", "🔬 Instance Explanation (SHAP)",
     "🧩 LIME Local Surrogate", "🔀 Counterfactual Explanations", "⚖️ Fairness Audit",
     "📈 Drift Detection", "📜 Explanation History"],
)
st.sidebar.divider()

datasets = api("GET", "/datasets/") or []
ds_names = [d["name"] for d in datasets]
models = api("GET", "/models/") or []
model_labels = {f"{m['id']} · {m['name']} ({m['task']})": m["id"] for m in models}

st.sidebar.markdown("### Active Model")
selected_label = st.sidebar.selectbox("Select a trained model", ["—"] + list(model_labels.keys()))
active_model_id = model_labels.get(selected_label)
st.sidebar.divider()
st.sidebar.caption("Engine: scikit-learn RandomForest · SHAP TreeExplainer · from-scratch LIME surrogate · NumPy/SciPy")


# ============================================================== PAGE 1
if page == "📁 Data & Model Training":
    st.markdown("## Data & Model Training")
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 1 · Upload Dataset")
        uploaded = st.file_uploader("CSV file", type=["csv"])
        if uploaded and st.button("Upload Dataset", use_container_width=True):
            resp = requests.post(
                f"{BACKEND_URL}/datasets/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
            )
            if resp.status_code == 200:
                st.success(f"Uploaded '{uploaded.name}' successfully.")
                st.rerun()
            else:
                st.error(resp.json().get("detail", "Upload failed"))

        if datasets:
            st.markdown("**Available Datasets**")
            for d in datasets:
                st.write(f"📁 **{d['name']}** — {d['row_count']} rows")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("### 2 · Train a Model")
        if not ds_names:
            st.info("Upload a dataset first.")
        else:
            ds_choice = st.selectbox("Dataset", ds_names)
            ds_info = next(d for d in datasets if d["name"] == ds_choice)
            target_col = st.selectbox("Target column", ds_info["columns"])
            task = st.radio("Task type", ["classification", "regression"], horizontal=True)
            model_name = st.text_input("Model name", value=f"{ds_choice}_model")
            test_size = st.slider("Test set fraction", 0.1, 0.5, 0.2, 0.05)
            n_estimators = st.slider("Number of trees", 50, 500, 200, 50)

            if st.button("🚀 Train Model", type="primary", use_container_width=True):
                resp = api("POST", "/models/train", json={
                    "dataset_name": ds_choice, "model_name": model_name, "target_column": target_col,
                    "task": task, "test_size": test_size, "n_estimators": n_estimators,
                })
                if resp:
                    st.success(f"Model '{resp['name']}' trained (id={resp['model_id']}).")
                    st.json(resp["metrics"])
                    st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================== PAGE 2
elif page == "🌐 Global Feature Importance":
    st.markdown("## Global Feature Importance (SHAP)")
    st.caption("Which features drive this model's predictions overall, averaged across the test set.")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        resp = api("GET", f"/explain/global-shap/{active_model_id}")
        if resp:
            df = pd.DataFrame(resp["importance"])
            fig = go.Figure(go.Bar(
                x=df["mean_abs_shap"], y=df["feature"], orientation="h",
                marker=dict(color=df["mean_abs_shap"], colorscale="Purples"),
            ))
            fig.update_layout(
                title="Mean |SHAP value| per feature", plot_bgcolor="white", paper_bgcolor="white",
                height=420, yaxis=dict(autorange="reversed"), xaxis_title="Mean |SHAP value|",
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.table(df.round(4))
            st.markdown('</div>', unsafe_allow_html=True)


# ============================================================== PAGE 3
elif page == "🔬 Instance Explanation (SHAP)":
    st.markdown("## Per-Instance Explanation (SHAP)")
    st.caption("Why did the model make THIS specific prediction? Every feature's exact contribution.")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        row_idx = st.number_input("Test-set row index", min_value=0, value=0, step=1)
        if st.button("🔬 Explain This Prediction", type="primary"):
            resp = api("POST", "/explain/instance-shap", json={"model_id": active_model_id, "row_index": int(row_idx)})
            if resp:
                c1, c2 = st.columns(2)
                c1.markdown(f'<div class="metric-tile tile-indigo"><h4>Prediction</h4><div class="val">{resp["prediction"]}</div></div>', unsafe_allow_html=True)
                c2.markdown(f'<div class="metric-tile tile-violet"><h4>Base Value</h4><div class="val">{resp["base_value"]:.3f}</div></div>', unsafe_allow_html=True)

                df = pd.DataFrame(resp["contributions"])
                colors = ["#ec4899" if v > 0 else "#4f46e5" for v in df["shap_value"]]
                fig = go.Figure(go.Bar(x=df["shap_value"], y=df["feature"], orientation="h", marker_color=colors))
                fig.update_layout(title="SHAP contribution per feature (pink = pushes prediction up, indigo = pushes down)",
                                   plot_bgcolor="white", paper_bgcolor="white", height=420,
                                   yaxis=dict(autorange="reversed"), xaxis_title="SHAP value")
                st.plotly_chart(fig, use_container_width=True)
                st.table(df.round(4))


# ============================================================== PAGE 4
elif page == "🧩 LIME Local Surrogate":
    st.markdown("## LIME-Style Local Surrogate Explanation")
    st.caption("A locally-faithful linear approximation of the model's behavior right around this instance — implemented from scratch.")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        row_idx = st.number_input("Test-set row index", min_value=0, value=0, step=1, key="lime_row")
        if st.button("🧩 Explain with LIME", type="primary"):
            resp = api("POST", "/explain/lime", json={"model_id": active_model_id, "row_index": int(row_idx)})
            if resp:
                c1, c2 = st.columns(2)
                c1.markdown(f'<div class="metric-tile tile-pink"><h4>Prediction</h4><div class="val">{resp["prediction"]}</div></div>', unsafe_allow_html=True)
                c2.markdown(f'<div class="metric-tile tile-teal"><h4>Surrogate Fit (R²)</h4><div class="val">{resp["surrogate_r2"]:.3f}</div></div>', unsafe_allow_html=True)
                st.caption("A low R² means the local linear surrogate doesn't fit this neighborhood well — treat the attributions with more caution.")

                df = pd.DataFrame(resp["contributions"])
                colors = ["#ec4899" if v > 0 else "#4f46e5" for v in df["local_weight"]]
                fig = go.Figure(go.Bar(x=df["local_weight"], y=df["feature"], orientation="h", marker_color=colors))
                fig.update_layout(title="Local linear weight per feature", plot_bgcolor="white", paper_bgcolor="white",
                                   height=420, yaxis=dict(autorange="reversed"), xaxis_title="Local weight")
                st.plotly_chart(fig, use_container_width=True)
                st.table(df.round(4))


# ============================================================== PAGE 5
elif page == "🔀 Counterfactual Explanations":
    st.markdown("## Counterfactual Explanations")
    st.caption("What's the smallest change to this instance that would flip the model's decision?")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        row_idx = st.number_input("Test-set row index", min_value=0, value=0, step=1, key="cf_row")
        if st.button("🔀 Find Counterfactual", type="primary"):
            resp = api("POST", "/explain/counterfactual", json={"model_id": active_model_id, "row_index": int(row_idx)})
            if resp:
                c1, c2, c3 = st.columns(3)
                c1.markdown(f'<div class="metric-tile tile-indigo"><h4>Original Prediction</h4><div class="val">{resp["original_prediction"]}</div></div>', unsafe_allow_html=True)
                c2.markdown(f'<div class="metric-tile tile-violet"><h4>Final Prediction</h4><div class="val">{resp["final_prediction"]}</div></div>', unsafe_allow_html=True)
                flipped_txt = "✅ Yes" if resp.get("flipped_decision") else "❌ No"
                c3.markdown(f'<div class="metric-tile tile-pink"><h4>Decision Flipped</h4><div class="val">{flipped_txt}</div></div>', unsafe_allow_html=True)

                if resp["changed_features"]:
                    df = pd.DataFrame(resp["changed_features"])
                    st.markdown("### What would need to change")
                    st.table(df.round(3))
                else:
                    st.info("No feature changes were found that improved the target outcome within the search budget.")


# ============================================================== PAGE 6
elif page == "⚖️ Fairness Audit":
    st.markdown("## Fairness Audit")
    st.caption("Compare model predictions across groups of a sensitive attribute to check for disparate treatment.")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        model_info = next(m for m in models if m["id"] == active_model_id)
        ds_info = next((d for d in datasets if d["name"] == model_info["dataset_name"]), None)
        sensitive_options = ds_info["columns"] if ds_info else []
        sensitive_col = st.selectbox("Sensitive attribute column", sensitive_options)

        if st.button("⚖️ Run Fairness Audit", type="primary"):
            resp = api("POST", "/explain/fairness", json={"model_id": active_model_id, "sensitive_column": sensitive_col})
            if resp:
                verdict = resp["verdict"]
                cls = {"PASS": "verdict-pass", "WARN": "verdict-warn", "FAIL": "verdict-fail"}[verdict]
                st.markdown(f'<span class="{cls}">{verdict}</span> &nbsp; {resp["verdict_reason"]}', unsafe_allow_html=True)

                c1, c2 = st.columns(2)
                c1.metric("Demographic Parity Difference", f"{resp['demographic_parity_difference']:.3f}")
                if resp["disparate_impact_ratio"] is not None:
                    c2.metric("Disparate Impact Ratio", f"{resp['disparate_impact_ratio']:.3f}")

                st.markdown("### Per-Group Statistics")
                gdf = pd.DataFrame(resp["group_stats"]).T.reset_index().rename(columns={"index": "group"})
                st.table(gdf.round(3))

                fig = go.Figure(go.Bar(x=gdf["group"], y=gdf["positive_rate"], marker_color="#7c3aed"))
                fig.update_layout(title="Positive Prediction Rate by Group", plot_bgcolor="white",
                                   paper_bgcolor="white", height=350)
                st.plotly_chart(fig, use_container_width=True)


# ============================================================== PAGE 7
elif page == "📈 Drift Detection":
    st.markdown("## Data Drift Detection")
    st.caption("Compare a reference distribution (e.g. training data) against a current one (e.g. recent production inputs).")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        c1, c2 = st.columns(2)
        ref_ds = c1.selectbox("Reference dataset", ds_names, key="ref_ds")
        cur_ds = c2.selectbox("Current dataset", ds_names, key="cur_ds", index=min(1, len(ds_names) - 1))

        if st.button("📈 Detect Drift", type="primary"):
            resp = api("POST", "/explain/drift", json={
                "model_id": active_model_id, "reference_dataset": ref_ds, "current_dataset": cur_ds,
            })
            if resp:
                df = pd.DataFrame(resp["drift_report"])
                color_map = {"low": "#14b8a6", "moderate": "#f59e0b", "high": "#ec4899"}
                colors = [color_map.get(s, "#94a3b8") for s in df["drift_severity"]]
                fig = go.Figure(go.Bar(x=df["feature"], y=df["psi"], marker_color=colors))
                fig.update_layout(title="Population Stability Index (PSI) by Feature — teal=low, amber=moderate, pink=high",
                                   plot_bgcolor="white", paper_bgcolor="white", height=400, yaxis_title="PSI")
                st.plotly_chart(fig, use_container_width=True)
                st.table(df.round(4))


# ============================================================== PAGE 8
elif page == "📜 Explanation History":
    st.markdown("## Explanation History")
    if not active_model_id:
        st.info("Select a trained model from the sidebar.")
    else:
        history = api("GET", f"/explain/history/{active_model_id}") or []
        if not history:
            st.info("No explanations run yet for this model.")
        for run in history:
            with st.expander(f"{run['run_type'].upper()} — {run['created_at']}"):
                st.json(run["result"])
