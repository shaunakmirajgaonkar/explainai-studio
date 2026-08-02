"""
ExplainAI Studio — Explainability Engine
--------------------------------------------
Implements, from scratch and 100% locally:

  * Model wrapper: trains a scikit-learn classifier/regressor on uploaded
    tabular data (RandomForest by default — fast, strong baseline, and
    directly compatible with SHAP's TreeExplainer).
  * SHAP explanations (global + per-instance) via the `shap` library's
    TreeExplainer — exact, fast Shapley values for tree ensembles.
  * A from-scratch LIME-style local surrogate explainer: perturbs the
    instance's neighborhood, fits a local weighted linear model, and
    reports which features drove THIS prediction — implemented directly
    (not via the `lime` package) so the mechanics are fully transparent.
  * Counterfactual explanations: greedy per-feature search for the
    smallest input change that flips the model's decision.
  * Fairness audit: demographic parity, disparate impact, equal
    opportunity, predictive parity across a sensitive attribute.
  * Drift detection: KS-test / PSI between a reference and current
    feature distribution, to catch when a deployed model's inputs have
    shifted from what it was trained on.

No cloud dependency: numpy / pandas / scikit-learn / shap only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False


# ======================================================== MODEL WRAPPER
@dataclass
class TrainedModel:
    model: object
    scaler: StandardScaler
    feature_names: list[str]
    task: str                     # classification | regression
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: Optional[list] = None
    metrics: dict = field(default_factory=dict)


def train_model(
    df: pd.DataFrame, target_column: str, task: str = "classification",
    test_size: float = 0.2, n_estimators: int = 200, random_state: int = 42,
) -> TrainedModel:
    feature_names = [c for c in df.select_dtypes(include="number").columns if c != target_column]
    X = df[feature_names].values.astype(float)
    y = df[target_column].values

    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    if task == "classification":
        y = y.astype(int)
        class_names = sorted(np.unique(y).tolist())
    else:
        y = y.astype(float)
        class_names = None

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size, random_state=random_state,
        stratify=y if task == "classification" else None,
    )

    if task == "classification":
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=8, random_state=random_state)
    else:
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=8, random_state=random_state)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    if task == "classification":
        metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds, average="weighted", zero_division=0)),
        }
    else:
        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
            "r2": float(r2_score(y_test, preds)),
        }

    return TrainedModel(
        model=model, scaler=scaler, feature_names=feature_names, task=task,
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        class_names=class_names, metrics=metrics,
    )


# ======================================================== SHAP EXPLANATIONS
def global_shap_importance(tm: TrainedModel, sample_size: int = 200) -> list[dict]:
    if not _SHAP_AVAILABLE:
        return _fallback_global_importance(tm)

    n = min(sample_size, len(tm.X_test))
    X_sample = tm.X_test[:n]
    explainer = shap.TreeExplainer(tm.model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        # older shap API: one (samples, features) array per class
        abs_vals = np.mean([np.abs(sv) for sv in shap_values], axis=0)
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # newer shap API: single (samples, features, classes) array
        abs_vals = np.abs(shap_values).mean(axis=2)
    else:
        abs_vals = np.abs(shap_values)

    mean_abs = abs_vals.mean(axis=0)
    mean_abs = np.asarray(mean_abs).flatten()
    order = np.argsort(mean_abs)[::-1]
    return [
        {"feature": tm.feature_names[i], "mean_abs_shap": float(mean_abs[i])}
        for i in order
    ]


def instance_shap_explanation(tm: TrainedModel, row_index: int) -> dict:
    if not _SHAP_AVAILABLE:
        return _fallback_instance_importance(tm, row_index)

    x = tm.X_test[row_index: row_index + 1]
    explainer = shap.TreeExplainer(tm.model)
    shap_values = explainer.shap_values(x)

    if isinstance(shap_values, list):
        # older shap API: list of (samples, features) arrays, one per class
        pred_class = int(tm.model.predict(x)[0])
        class_idx = tm.class_names.index(pred_class) if tm.class_names else 0
        vals = shap_values[class_idx][0]
        base_value = np.atleast_1d(explainer.expected_value)[class_idx]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # newer shap API: single (samples, features, classes) array
        pred_class = int(tm.model.predict(x)[0])
        class_idx = tm.class_names.index(pred_class) if tm.class_names else 0
        vals = shap_values[0, :, class_idx]
        base_value = np.atleast_1d(explainer.expected_value)[class_idx]
    else:
        vals = np.array(shap_values).flatten()
        base_value = float(np.atleast_1d(explainer.expected_value)[0])

    contributions = sorted(
        [{"feature": tm.feature_names[i], "value": float(x[0, i]), "shap_value": float(vals[i])}
         for i in range(len(tm.feature_names))],
        key=lambda d: abs(d["shap_value"]), reverse=True,
    )
    prediction = tm.model.predict(x)[0]
    return {
        "row_index": row_index,
        "prediction": float(prediction) if tm.task == "regression" else int(prediction),
        "base_value": float(base_value),
        "contributions": contributions,
    }


def _fallback_global_importance(tm: TrainedModel) -> list[dict]:
    """If shap isn't installed, fall back to the model's built-in impurity importances."""
    importances = tm.model.feature_importances_
    order = np.argsort(importances)[::-1]
    return [{"feature": tm.feature_names[i], "mean_abs_shap": float(importances[i])} for i in order]


def _fallback_instance_importance(tm: TrainedModel, row_index: int) -> dict:
    """Fallback local explanation via LIME-style surrogate when shap isn't available."""
    return lime_style_explanation(tm, row_index)


# ======================================================== LIME-STYLE SURROGATE
def lime_style_explanation(
    tm: TrainedModel, row_index: int, n_samples: int = 500, kernel_width: float = 0.75, seed: int = 0,
) -> dict:
    """
    From-scratch local surrogate explanation (the core LIME idea):
    1. Perturb the instance by adding Gaussian noise in scaled feature space.
    2. Get the black-box model's predictions on the perturbed samples.
    3. Weight each sample by proximity to the original instance (RBF kernel).
    4. Fit a weighted linear (Ridge) model on the perturbed samples.
    5. The linear model's coefficients are the local feature attributions.
    """
    rng = np.random.default_rng(seed)
    x0 = tm.X_test[row_index]
    n_features = len(x0)

    perturbations = rng.normal(0, 1.0, size=(n_samples, n_features))
    X_perturbed = x0 + perturbations

    if tm.task == "classification":
        pred_class = int(tm.model.predict(x0.reshape(1, -1))[0])
        class_idx = list(tm.model.classes_).index(pred_class)
        y_perturbed = tm.model.predict_proba(X_perturbed)[:, class_idx]
    else:
        y_perturbed = tm.model.predict(X_perturbed)

    distances = np.linalg.norm(X_perturbed - x0, axis=1)
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

    surrogate = Ridge(alpha=1.0)
    surrogate.fit(X_perturbed, y_perturbed, sample_weight=weights)

    contributions = sorted(
        [{"feature": tm.feature_names[i], "value": float(x0[i]), "local_weight": float(surrogate.coef_[i])}
         for i in range(n_features)],
        key=lambda d: abs(d["local_weight"]), reverse=True,
    )
    prediction = tm.model.predict(x0.reshape(1, -1))[0]
    return {
        "row_index": row_index,
        "prediction": float(prediction) if tm.task == "regression" else int(prediction),
        "surrogate_r2": float(surrogate.score(X_perturbed, y_perturbed, sample_weight=weights)),
        "contributions": contributions,
        "method": "lime_style_local_surrogate",
    }


# ======================================================== COUNTERFACTUALS
def find_counterfactual(
    tm: TrainedModel, row_index: int, target_class: Optional[int] = None,
    max_steps: int = 200, step_size: float = 0.1,
) -> dict:
    """
    Greedy counterfactual search: at each step, try nudging every feature
    by +/- step_size (in scaled space) and take whichever single-feature
    move most increases the model's probability of the target class
    (classification) or moves the prediction toward the target direction
    (regression). Stops once the decision flips or max_steps is reached.
    """
    x = tm.X_test[row_index].copy()
    original_pred = tm.model.predict(x.reshape(1, -1))[0]

    if tm.task == "classification":
        classes = list(tm.model.classes_)
        if target_class is None:
            # default target: the "next most likely" class
            proba = tm.model.predict_proba(x.reshape(1, -1))[0]
            order = np.argsort(proba)[::-1]
            target_class = classes[order[1]] if len(order) > 1 else classes[order[0]]
        target_idx = classes.index(target_class)

        def score(vec):
            return tm.model.predict_proba(vec.reshape(1, -1))[0, target_idx]
    else:
        target_value = target_class if target_class is not None else float(original_pred) * 1.2

        def score(vec):
            return -abs(tm.model.predict(vec.reshape(1, -1))[0] - target_value)

    changes = []
    current = x.copy()
    for step in range(max_steps):
        if tm.task == "classification":
            current_pred = tm.model.predict(current.reshape(1, -1))[0]
            if current_pred == target_class:
                break
        best_gain, best_feature, best_vec = -np.inf, None, None
        base_score = score(current)
        for i in range(len(current)):
            for direction in (1, -1):
                trial = current.copy()
                trial[i] += direction * step_size
                gain = score(trial) - base_score
                if gain > best_gain:
                    best_gain, best_feature, best_vec = gain, i, trial
        if best_gain <= 0 or best_feature is None:
            break
        changes.append({"feature": tm.feature_names[best_feature], "step": step + 1})
        current = best_vec

    final_pred = tm.model.predict(current.reshape(1, -1))[0]
    flipped = (tm.task == "classification" and final_pred == target_class)

    # Summarize net change per feature, un-scaling back to original units
    orig_unscaled = tm.scaler.inverse_transform(x.reshape(1, -1))[0]
    final_unscaled = tm.scaler.inverse_transform(current.reshape(1, -1))[0]
    feature_deltas = [
        {
            "feature": tm.feature_names[i],
            "original_value": float(orig_unscaled[i]),
            "counterfactual_value": float(final_unscaled[i]),
            "delta": float(final_unscaled[i] - orig_unscaled[i]),
        }
        for i in range(len(tm.feature_names))
        if abs(final_unscaled[i] - orig_unscaled[i]) > 1e-6
    ]
    feature_deltas.sort(key=lambda d: abs(d["delta"]), reverse=True)

    return {
        "row_index": row_index,
        "original_prediction": float(original_pred) if tm.task == "regression" else int(original_pred),
        "final_prediction": float(final_pred) if tm.task == "regression" else int(final_pred),
        "target_class": (float(target_class) if tm.task == "regression" else int(target_class)) if target_class is not None else None,
        "flipped_decision": bool(flipped) if tm.task == "classification" else None,
        "n_steps_taken": len(changes),
        "changed_features": feature_deltas,
    }


# ======================================================== FAIRNESS AUDIT
def fairness_audit(tm: TrainedModel, sensitive_values: np.ndarray) -> dict:
    """
    Computes standard group-fairness metrics comparing model predictions
    across groups of a sensitive attribute (e.g. age band, region code —
    any column the user designates, evaluated on the held-out test set).
    """
    preds = tm.model.predict(tm.X_test)
    groups = np.unique(sensitive_values)
    if len(groups) < 2:
        raise ValueError("Sensitive attribute must have at least 2 groups in the test set.")

    group_stats = {}
    for g in groups:
        mask = sensitive_values == g
        pos_rate = float(np.mean(preds[mask] == 1)) if tm.task == "classification" else float(np.mean(preds[mask]))
        group_stats[str(g)] = {
            "n": int(mask.sum()),
            "positive_rate": pos_rate,
        }
        if tm.task == "classification":
            y_true_g = tm.y_test[mask]
            preds_g = preds[mask]
            tpr_mask = y_true_g == 1
            tpr = float(np.mean(preds_g[tpr_mask] == 1)) if tpr_mask.sum() > 0 else None
            ppv = float(np.mean(y_true_g[preds_g == 1] == 1)) if (preds_g == 1).sum() > 0 else None
            group_stats[str(g)]["true_positive_rate"] = tpr
            group_stats[str(g)]["precision"] = ppv

    rates = [v["positive_rate"] for v in group_stats.values()]
    demographic_parity_diff = float(max(rates) - min(rates))
    disparate_impact = float(min(rates) / max(rates)) if max(rates) > 0 else None

    verdict = "PASS"
    if disparate_impact is not None and disparate_impact < 0.8:
        verdict = "FAIL"
    elif demographic_parity_diff > 0.1:
        verdict = "WARN"

    return {
        "group_stats": group_stats,
        "demographic_parity_difference": demographic_parity_diff,
        "disparate_impact_ratio": disparate_impact,
        "verdict": verdict,
        "verdict_reason": (
            "Disparate impact ratio below the 0.8 four-fifths rule threshold." if verdict == "FAIL"
            else "Demographic parity difference exceeds 0.10." if verdict == "WARN"
            else "No fairness threshold violated on the metrics computed."
        ),
    }


# ======================================================== DRIFT DETECTION
def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, feature_names: list[str]) -> list[dict]:
    """
    Per-feature drift check between a reference distribution (e.g.
    training data) and a current distribution (e.g. recent production
    inputs), via the Kolmogorov-Smirnov test and Population Stability
    Index (PSI) — the two standard, explainable drift metrics.
    """
    results = []
    for feat in feature_names:
        ref_vals = reference[feat].dropna().values.astype(float)
        cur_vals = current[feat].dropna().values.astype(float)
        if len(ref_vals) < 2 or len(cur_vals) < 2:
            continue

        ks_stat, ks_pvalue = stats.ks_2samp(ref_vals, cur_vals)

        bins = np.quantile(ref_vals, np.linspace(0, 1, 11))
        bins[0], bins[-1] = -np.inf, np.inf
        ref_hist, _ = np.histogram(ref_vals, bins=bins)
        cur_hist, _ = np.histogram(cur_vals, bins=bins)
        ref_pct = np.clip(ref_hist / max(ref_hist.sum(), 1), 1e-6, None)
        cur_pct = np.clip(cur_hist / max(cur_hist.sum(), 1), 1e-6, None)
        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

        severity = "high" if psi > 0.25 else "moderate" if psi > 0.1 else "low"
        results.append({
            "feature": feat,
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
            "psi": psi,
            "drift_severity": severity,
            "reference_mean": float(np.mean(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
        })

    results.sort(key=lambda d: d["psi"], reverse=True)
    return results
