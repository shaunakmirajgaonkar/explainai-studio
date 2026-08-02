# Changelog

## [1.0.0] - Initial Release
### Added
- FastAPI backend: dataset upload, model training, and 6 explanation endpoint types
- SHAP integration (global importance + per-instance) via TreeExplainer
- From-scratch LIME-style local surrogate explainer
- Greedy counterfactual search
- Fairness audit (demographic parity, disparate impact, TPR/precision by group)
- Drift detection (KS-test + PSI) between reference and current datasets
- Colorful Streamlit dashboard: training, global/instance SHAP, LIME, counterfactuals,
  fairness, drift, explanation history
- Synthetic loan-default sample dataset with known ground-truth drivers and injected drift variant

### Fixed during development
- `global_shap_importance` / `instance_shap_explanation` crashed on modern `shap` versions
  that return a single 3D array `(samples, features, classes)` instead of a list of
  per-class arrays — added shape detection for both API styles.
- Counterfactual `target_class` returned a numpy scalar that FastAPI couldn't serialize —
  cast to plain Python int/float before returning.
