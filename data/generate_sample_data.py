"""
Generates a synthetic loan-default classification dataset with a known
data-generating process (income and credit_score genuinely drive default
risk; region is included as a sensitive attribute for the fairness audit
demo), plus a "current" variant with injected income drift for the
drift-detection demo.
"""
import numpy as np
import pandas as pd

np.random.seed(0)
N = 1000

age = np.random.normal(45, 12, N).clip(18, 90)
income = np.random.normal(50000, 15000, N).clip(10000, 150000)
credit_score = np.random.normal(650, 80, N).clip(300, 850)
region = np.random.choice([0, 1], N)  # sensitive attribute for fairness audit

logit = -0.00005 * income + -0.01 * credit_score + 0.3 * region + np.random.normal(0, 1, N)
default = (logit > np.median(logit)).astype(int)

df = pd.DataFrame({
    "age": age, "income": income, "credit_score": credit_score,
    "region": region, "default": default,
})
df.to_csv("loan_default_sample.csv", index=False)
print("Wrote loan_default_sample.csv with", len(df), "rows")

# A "current" snapshot with injected income drift, for the drift detection demo
df_current = df.copy()
df_current["income"] = df_current["income"] * 1.3
df_current.to_csv("loan_default_current.csv", index=False)
print("Wrote loan_default_current.csv (30% income drift injected)")
