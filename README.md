# ExplainAI Studio

**A production-ready, 100% local Explainable AI (XAI) platform.**

ExplainAI Studio helps data scientists, ML engineers, and business teams understand, validate, and trust machine learning models — revealing *why* a model made a decision, which features mattered most, how changing inputs would flip the outcome, and whether the model treats groups fairly or has drifted from its training distribution. Everything runs entirely on your own machine.

## Core Capabilities

| Capability | Method |
|---|---|
| Global feature importance | SHAP TreeExplainer, averaged across the test set |
| Per-instance explanation | Exact SHAP values for a single prediction |
| Local surrogate explanation | From-scratch LIME-style perturb-and-fit-linear-model |
| Counterfactual explanations | Greedy per-feature search for the smallest decision-flipping change |
| Fairness audit | Demographic parity, disparate impact ratio, per-group TPR/precision, automated PASS/WARN/FAIL |
| Drift detection | KS-test + Population Stability Index (PSI) per feature |

## Architecture

```
explainai-studio/
├── backend/app/
│   ├── core/
│   │   ├── xai_engine.py     Model training, SHAP, LIME surrogate, counterfactuals, fairness, drift
│   │   └── schemas.py
│   ├── models/db.py           SQLAlchemy models (SQLite, trained models pickled)
│   ├── routers/                datasets.py, models.py, explain.py
│   └── main.py
├── dashboard/app.py            Colorful Streamlit dashboard
├── data/generate_sample_data.py
└── doc/ARCHITECTURE.md
```

## Quick Start

### Backend
```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
uvicorn app.main:app --reload --port 8000
```

### Dashboard
```bash
cd dashboard
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp ../.env.example .env
streamlit run app.py
```

### Try it
```bash
cd data && python3 generate_sample_data.py
```
This produces `loan_default_sample.csv` (with a known data-generating process: income and credit_score genuinely drive default risk, region is a sensitive attribute) and `loan_default_current.csv` (same data with 30% income drift injected).

1. Upload both CSVs in **Data & Model Training**
2. Train a model on `loan_default_sample` (target: `default`, task: classification)
3. **Global Feature Importance** — confirm SHAP correctly identifies income/credit_score as top drivers
4. **Instance Explanation** — see exactly why one specific applicant was scored the way they were
5. **Counterfactual Explanations** — see the smallest change that would flip a denial to an approval
6. **Fairness Audit** — check for disparate impact across `region`
7. **Drift Detection** — compare `loan_default_sample` vs `loan_default_current`, should flag `income` as high drift

## Notes on the LIME implementation

This platform implements the LIME algorithm **from scratch** (perturb the instance's neighborhood → weight by proximity → fit a local Ridge regression) rather than importing the `lime` package, so the exact mechanics are transparent and auditable. SHAP explanations use the real `shap` library's `TreeExplainer` for exact, fast Shapley values on tree ensembles.

## License
See `LICENSE`.
