# Contributing to ExplainAI Studio

## Development setup
1. Fork and clone the repo.
2. Set up backend and dashboard virtualenvs as described in `README.md`.

## Guidelines
- Keep the platform 100% local — no cloud SDKs or API keys.
- If you touch `xai_engine.py`, re-run a full smoke test across all 6 explanation types
  before submitting — SHAP's output shape has changed across versions before and will
  likely change again.
- Follow PEP8.

## Submitting changes
Open a pull request describing the change, why it's needed, and how it was tested.
