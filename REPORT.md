# Fraud Detection — Modeling Report

Detecting fraudulent users from transaction behavior and account attributes.
Target: `IS_FRAUDSTER` (user level, ~3% prevalence). Data split user-disjoint into
train / val / test.

---

## 1. Approach

The raw data ships with user-level account attributes (email, phone country, KYC,
country, terms version, account state) and a separate transaction log. The core
hypothesis — borne out below — is that **fraud is better revealed by how a user
*transacts* than by their static account attributes.** The work therefore centered
on deriving per-user behavioral features from the transaction log via EDA, each
validated against the fraud label before inclusion.

All features are either per-user aggregates or fixed-constant rules. Because the
splits are user-disjoint, per-user aggregates cannot leak across splits. The
one-hot column space and imputation medians are fit on **train only**
(`feature_pipeline.py`).

---

## 2. Validated signal axes

Each feature was tested at the user level (Mann-Whitney U, skew-robust). Five
independent axes survived correlation screening (all pairwise |Spearman| < 0.6):

| Feature | Axis | Evidence (univariate) |
|---|---|---|
| `amt_mean` | Transaction magnitude | p ≈ 2e-83 |
| `max_burst_24` | Velocity — peak #txn / rolling 24h | p ≈ 4e-15 |
| `median_gap_h` | Velocity — cadence between txns | p ≈ 7e-9 |
| `night_frac` | Time-of-day — share at 22:00–03:00 | p ≈ 5e-11 (robust to n≥5) |
| `cashout_share` | Type mix — share BANK_TRANSFER/ATM | p ≈ 2e-49 |
| `minos_share` | Source channel — share via MINOS | p ≈ 5.7e-203 |
| `manu_share` | Entry method — manual entry (secondary) | p ≈ 1.2e-3 |
| `ever_crypto` | Crypto use (retained; no measured signal) | n.s. (0.1% prevalence) |

Key behavioral findings: fraudsters transact in larger amounts, in tighter time
bursts (≈3× faster cadence), more at night, far more via cash-out rails
(BANK_TRANSFER/ATM: 25% of their txns vs 3.5%), and disproportionately through the
MINOS source channel.

---

## 3. Leakage screening

Leakage was actively hunted, not assumed away.

- **`STATE` — removed (target leak).** `STATE == LOCKED` ⟺ `IS_FRAUDSTER` perfectly
  (accounts are locked *because* fraud is caught). It is an outcome of detection,
  unavailable at prediction time, and gave every model AUC = 1.0. Excluded.
- **`minos_share` — validated, provisional.** Statistically the strongest single
  feature. A timeline test (position of MINOS txns within each user's history)
  showed mid-history usage for both classes (median ≈0.53 vs 0.55), ruling out a
  post-detection channel; 833 non-fraud users also use it. Retained, but flagged
  provisional pending confirmation of what MINOS is operationally (opaque internal
  code). Ablation: removing it drops test-time PR-AUC ≈0.79 → 0.55.
- **`has_valid_txn`.** Users with no amount-valid transactions are 100% non-fraud in
  train (likely a labeling artifact — fraud is identified *via* transactions).
  Retained but found to carry ~0 permutation importance (not load-bearing).

Standing check adopted: any feature with single-feature AUC ≈ 1.0 is treated as
leakage until proven otherwise.

---

## 4. Models & metric choice

At 3% prevalence, accuracy is meaningless (predicting "never fraud" scores 97%).
**Model selection used PR-AUC** (average precision); the **deployment goal was
recall** ("catch as many fraudsters as possible"), with precision as a guardrail.
Imbalance handled via `class_weight='balanced'` (sklearn) / `scale_pos_weight` (XGB),
not resampling.

| Model | Val PR-AUC | Train–Val gap | Notes |
|---|---|---|---|
| Decision Tree | 0.441 | 0.162 | weak + overfit |
| Logistic Regression | 0.643 | **0.009** | most honest baseline, lower ceiling |
| Random Forest | 0.702 | 0.153 | moderate overfit |
| XGBoost (default) | 0.758 | 0.242 | best but severely overfit (train 0.999) |
| **XGBoost (regularized)** | **0.793** | **0.124** | **chosen** |

Regularizing XGBoost (`max_depth=3`, `learning_rate=0.03`, `min_child_weight=5`,
`reg_lambda=5`, `gamma=1`, subsample/colsample 0.7, early stopping → ~306 trees)
both cut overfitting (train 0.999 → 0.917) **and raised** validation PR-AUC.

---

## 5. Final result (sealed test set)

Regularized XGBoost, decision threshold 0.304 (chosen on validation for ~90% recall):

| Metric | Test |
|---|---|
| **PR-AUC** | **0.790** (≈ val 0.793 → no leakage / overfit; ~29× the 0.027 baseline) |
| ROC-AUC | 0.974 |
| **Fraud recall** | **89.6%** — 43 of 48 fraudsters caught (5 missed) |
| Fraud precision | 36.1% — 76 false positives |

Test ≈ validation confirms the model generalizes honestly.

---

## 6. What actually drove the model (ablation)

Group ablations settle whether the hand-engineered features earned their place:

| Feature set | # features | Val PR-AUC |
|---|---|---|
| User/categorical attributes only | 44 | 0.113 |
| **Hand-engineered transaction features only** | **9** | **0.678** |
| Full | 53 | 0.803 |

The 9 EDA-derived transaction features deliver **84% of full performance with one
sixth the features**, while the 44 shipped account attributes barely beat random
(0.113) on their own and add only ~0.12 on top. Permutation importance agrees:
`minos_share` (0.59) and `amt_mean` (0.16) dominate, followed by the velocity /
type-mix cluster. **Domain-driven feature engineering beat the convenience columns
~6-to-1** — the central result of the project.

---

## 7. Limitations

- `minos_share` is an opaque internal code; its meaning should be confirmed before
  production use, and it carries distribution-shift risk. `cashout_share` is the
  stable, interpretable backstop.
- Timestamps are likely in a single server timezone, so `night_frac` reflects
  server-time, not each user's local time.
- ~28% of users have no amount-valid transactions; their behavioral features are
  imputed (train medians) and flagged via `has_valid_txn`.
- Small positive class (~200 fraudsters/train; ~41–48/eval split) → recall estimates
  carry ~2-point wobble per missed case.

---

## 8. Reproduce

```bash
python feature_pipeline.py      # data/{train,val,test}_uncleaned.csv -> *_cleaned.csv
# then run modeling.ipynb
```

Artifacts: `feature_pipeline.py` (cleaning + feature engineering),
`explorative_data_analysis.ipynb` (EDA + signal validation),
`modeling.ipynb` (model comparison, tuning, evaluation).
