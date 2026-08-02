# Architecture

## Overview
ExplainAI Studio is a two-tier local application: a FastAPI backend owning model
training and all explainability logic, and a Streamlit dashboard driving it via REST.
No cloud dependency anywhere in the stack.

## Model Training
`train_model` fits a `RandomForestClassifier`/`RandomForestRegressor` on the uploaded
dataset's numeric columns (excluding the target), after standardizing features with
`StandardScaler`. RandomForest was chosen deliberately: it's a strong general-purpose
baseline AND is directly compatible with SHAP's exact, fast `TreeExplainer` — avoiding
the need for slower model-agnostic approximations for the primary explanation path.

## SHAP Explanations
`global_shap_importance` and `instance_shap_explanation` both use `shap.TreeExplainer`.
A key implementation detail: different `shap` library versions return per-class SHAP
values differently — older versions return a **list** of `(samples, features)` arrays
(one per class), while newer versions return a single `(samples, features, classes)`
3D array. Both functions detect which shape they've received and handle it correctly;
this was caught as a real bug during development and is covered by the smoke test
described in `CONTRIBUTING.md`.

## LIME-Style Local Surrogate (from scratch)
Rather than importing the `lime` package, `lime_style_explanation` implements the
core LIME algorithm directly:
1. Perturb the instance by adding Gaussian noise in standardized feature space.
2. Query the black-box model's predictions (probability of the predicted class, for
   classification) on the perturbed neighborhood.
3. Weight each perturbed sample by an RBF-kernel proximity to the original instance.
4. Fit a weighted Ridge regression on the perturbed samples.
5. The linear model's coefficients ARE the local feature attributions — and its R²
   is reported directly, so the dashboard can warn when the local surrogate doesn't
   actually fit well (a low R² means the attributions should be trusted less).

## Counterfactual Search
`find_counterfactual` runs a greedy search: at each step, try nudging every feature up
or down by a fixed step in standardized space, and take whichever single move most
increases the score toward the target class (classification) or target value
(regression). Stops as soon as the decision flips (classification) or the search
budget is exhausted. Results are un-scaled back to original feature units so the
"what would need to change" table is directly interpretable (e.g. "income: +$2,904").

## Fairness Audit
`fairness_audit` computes standard group-fairness metrics — demographic parity
difference, disparate impact ratio (flagging violations of the four-fifths rule),
true positive rate, and precision — across groups of a user-designated sensitive
column, evaluated on the held-out test set. Verdicts are automated (PASS/WARN/FAIL)
with an explicit textual reason, not just a raw number.

**Known approximation**: the sensitive attribute values are aligned to the test split
by matching row count from the tail of the dataset, since the exact train/test row
indices aren't currently persisted. This is accurate when the dataset resembles i.i.d.
samples (the common case for tabular demo/audit data) but should be hardened —
persisting real row indices — before treating this as a compliance-grade audit tool.

## Drift Detection
`detect_drift` compares a reference dataset (e.g. training data) against a current
one (e.g. recent production inputs) per feature, using two standard, explainable
metrics: the Kolmogorov-Smirnov two-sample test (statistical significance of a
distribution shift) and the Population Stability Index (PSI, the industry-standard
practical drift magnitude metric, with severity thresholds at 0.1 and 0.25).

## Persistence
SQLite stores dataset metadata, and trained models are **pickled directly into the
database** (see `SECURITY.md` for the corresponding caution about untrusted pickle
data). Every explanation run (SHAP, LIME, counterfactual, fairness, drift) is logged
with its parameters and results for a full audit trail.
