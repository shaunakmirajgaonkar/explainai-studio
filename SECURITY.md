# Security Policy

ExplainAI Studio runs entirely on local infrastructure, minimizing its external attack
surface — no model, data, or explanation ever leaves the machine.

## Reporting a Vulnerability
Report privately to: mirajgaonkarshaunak@gmail.com. Please do not open a public issue
for security vulnerabilities until a fix has been released.

## Scope notes
- Trained models are pickled directly into SQLite. Do not load model records from an
  untrusted database file — unpickling is not safe against maliciously crafted data.
- CORS is permissive (`*`) for local development convenience — restrict before exposing
  the API beyond localhost.
- The fairness audit's group alignment to the test split is approximate (matches by
  tail row count, not by tracked indices) — for a compliance-grade audit, extend the
  training pipeline to persist the exact train/test row indices.
