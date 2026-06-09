"""
Fraud-detection feature pipeline
================================

Turns the raw user-level split files (`{train,val,test}_uncleaned.csv`) plus the
shared `transactions.csv` / `currency_details.csv` into modelling-ready tables
(`{train,val,test}_cleaned.csv`).

It encapsulates every "angle" validated in explorative_data_analysis.ipynb:

  User-level (cleaned):
    - HAS_EMAIL
    - is_phone_same_as_country   (COUNTRY substring-in PHONE_COUNTRY)
    - KYC, STATE, TERMS_VERSION, COUNTRY   (categorical -> one-hot)
    - FAILED_SIGN_IN_ATTEMPTS
    (dropped on purpose: age_at_creation, hour, dayofweek, is_night, and the raw
     PHONE_COUNTRY / BIRTH_YEAR / CREATED_DATE used only to derive the above)

  Transaction-derived (per user; "strong" feature set from the EDA):
    - amt_mean        magnitude          (p~2e-83)
    - max_burst_24    velocity: peak #txn in any rolling 24h window  (p~4e-15)
    - median_gap_h    velocity: cadence  (p~7e-9)
    - night_frac      time-of-day, 22:00-03:00 share  (p~5e-11)
    - minos_share     source=MINOS share (p~5e-203; provisional - see note)
    - cashout_share   type in {BANK_TRANSFER, ATM} share  (p~2e-49)
  Documented secondary / retained-by-request:
    - manu_share      entry_method=manu share  (p~1.2e-3, weak)
    - ever_crypto     any crypto txn (0.1% prevalence, no measured signal)
  Data-quality flag:
    - has_valid_txn   1 if the user has >=1 amount-valid transaction
                      (NB: perfectly separates fraud in TRAIN - read the caveat
                       in the module note before trusting it.)

LEAKAGE POLICY
--------------
The split files are user-disjoint (verified: 0 ID overlap), so every per-user
aggregate is computed strictly within a split and cannot leak across splits.
The only things "learned" from data are fit on TRAIN ONLY and then applied
unchanged to val/test:
    * the one-hot column space (+ rare-category grouping for COUNTRY)
    * the medians used to impute amt_mean / median_gap_h
Everything else (night window, cash-out types, MINOS, crypto, burst window) is a
fixed constant. No scaling is baked into the output - add a StandardScaler
*inside* your logistic-regression pipeline (fit on train) if you need it.

Usage
-----
    python feature_pipeline.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Fixed configuration (NOT learned from data -> leakage-free)                  #
# --------------------------------------------------------------------------- #
DATA_DIR = Path("data")
DATASETS_DIR = Path("datasets")
TRANSACTIONS_CSV = DATASETS_DIR / "transactions.csv"
CURRENCY_CSV = DATASETS_DIR / "currency_details.csv"

SPLITS = {
    "train": DATA_DIR / "train_uncleaned.csv",
    "val": DATA_DIR / "val_uncleaned.csv",
    "test": DATA_DIR / "test_uncleaned.csv",
}
OUT = {name: DATA_DIR / f"{name}_cleaned.csv" for name in SPLITS}

# behaviour thresholds (mirror the EDA exactly)
NIGHT_START_H = 22            # night = hour >= 22 OR hour < 3
NIGHT_END_H = 3
CASHOUT_TYPES = ("BANK_TRANSFER", "ATM")
MINOS_SOURCE = "MINOS"
MANU_ENTRY = "manu"
BURST_WINDOW = "24h"

# one-hot
# NB: the user-level `STATE` column is intentionally EXCLUDED. It is target
# leakage: STATE == "LOCKED" <=> IS_FRAUDSTER (accounts are locked *because*
# fraud was detected), so it perfectly separates the label and is not available
# at prediction time. Do not add it back.
USER_CAT_COLS = ["KYC", "TERMS_VERSION", "COUNTRY"]
RARE_MIN_COUNT = 20          # train levels rarer than this get folded into "<col>=Other"
OTHER = "Other"

# kept user-level numeric/binary columns
USER_NUM_COLS = ["HAS_EMAIL", "is_phone_same_as_country", "FAILED_SIGN_IN_ATTEMPTS"]

# transaction features
TXN_SHARE_COLS = ["night_frac", "cashout_share", "minos_share", "manu_share"]  # NaN -> 0
TXN_ZERO_COLS = ["max_burst_24"]                                               # NaN -> 0
TXN_MEDIAN_COLS = ["amt_mean", "median_gap_h"]                                 # NaN -> train median

ID_COL = "ID"
TARGET = "IS_FRAUDSTER"


# --------------------------------------------------------------------------- #
# Fitted state (everything learned from TRAIN)                                 #
# --------------------------------------------------------------------------- #
@dataclass
class FitState:
    # per categorical column: the list of categories kept as their own dummy
    onehot_keep: dict[str, list] = field(default_factory=dict)
    # per categorical column: the full, ordered list of output dummy column names
    onehot_cols: dict[str, list[str]] = field(default_factory=dict)
    # medians used to impute numeric txn features
    medians: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Raw loading                                                                  #
# --------------------------------------------------------------------------- #
def load_transactions() -> pd.DataFrame:
    """Full transactions joined to IS_CRYPTO (shared across all splits)."""
    tx = pd.read_csv(TRANSACTIONS_CSV)
    ccy = pd.read_csv(CURRENCY_CSV)
    tx = tx.merge(ccy[["CCY", "IS_CRYPTO"]], left_on="CURRENCY",
                  right_on="CCY", how="left")
    tx["IS_CRYPTO"] = tx["IS_CRYPTO"].fillna(False).astype(bool)
    return tx


def load_users(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Feature engineering (no fitting here - pure per-row / per-user transforms)   #
# --------------------------------------------------------------------------- #
def engineer_user_features(users: pd.DataFrame) -> pd.DataFrame:
    """Clean the user table; keep the analysed columns, drop the rest."""
    df = users.copy()
    df = df.drop(columns=[c for c in ["Unnamed: 0"] if c in df.columns])

    # constant cleaning rule (not data-fit)
    df["TERMS_VERSION"] = df["TERMS_VERSION"].fillna("Unknown")

    # phone country contains the home country?  PHONE_COUNTRY looks like "GB||JE||IM"
    df["is_phone_same_as_country"] = df.apply(
        lambda r: str(r["COUNTRY"]) in str(r["PHONE_COUNTRY"]), axis=1
    ).astype(int)

    keep = [ID_COL, TARGET] + USER_NUM_COLS + USER_CAT_COLS
    return df[keep]


def engineer_txn_features(user_ids: pd.Index, tx_all: pd.DataFrame) -> pd.DataFrame:
    """Per-user transaction aggregates. Indexed by USER_ID.

    Amount/timing/share features use the amount-valid subset (matching the EDA,
    which dropped null AMOUNT_USD). ever_crypto comes from the FULL set because
    crypto rows have null AMOUNT_USD and would otherwise vanish.
    """
    tx = tx_all[tx_all["USER_ID"].isin(user_ids)].copy()

    # ever_crypto from the FULL set (covers users with no amount-valid txn too)
    ever_crypto = (
        tx.groupby("USER_ID")["IS_CRYPTO"].max().astype(int).rename("ever_crypto")
    )

    valid = tx[tx["AMOUNT_USD"].notna()].copy()
    if valid.empty:
        # no usable transactions in this split at all (shouldn't happen, but safe)
        feats = pd.DataFrame(index=pd.Index([], name="USER_ID"))
        return feats.join(ever_crypto, how="outer")

    valid["CREATED_DATE"] = pd.to_datetime(valid["CREATED_DATE"], format="ISO8601")
    hour = valid["CREATED_DATE"].dt.hour
    valid["is_night"] = ((hour >= NIGHT_START_H) | (hour < NIGHT_END_H)).astype(int)
    valid["is_cashout"] = valid["TYPE"].isin(CASHOUT_TYPES).astype(int)
    valid["is_minos"] = (valid["SOURCE"] == MINOS_SOURCE).astype(int)
    valid["is_manu"] = (valid["ENTRY_METHOD"] == MANU_ENTRY).astype(int)

    valid = valid.sort_values(["USER_ID", "CREATED_DATE"])

    # cadence: hours between a user's consecutive transactions
    valid["gap_h"] = (
        valid.groupby("USER_ID")["CREATED_DATE"].diff().dt.total_seconds() / 3600
    )

    # peak concentration: max # txns in any trailing 24h window, per user
    burst = (
        valid.set_index("CREATED_DATE")
        .groupby("USER_ID")["AMOUNT_USD"]
        .rolling(BURST_WINDOW)
        .count()
        .groupby(level="USER_ID")
        .max()
        .rename("max_burst_24")
    )

    agg = valid.groupby("USER_ID").agg(
        amt_mean=("AMOUNT_USD", "mean"),
        night_frac=("is_night", "mean"),
        cashout_share=("is_cashout", "mean"),
        minos_share=("is_minos", "mean"),
        manu_share=("is_manu", "mean"),
        median_gap_h=("gap_h", "median"),   # NaN for single-txn users
    )

    feats = agg.join(burst, how="left").join(ever_crypto, how="left")
    return feats


# --------------------------------------------------------------------------- #
# One-hot helpers (fit on train, applied everywhere)                           #
# --------------------------------------------------------------------------- #
def _onehot_fit(df: pd.DataFrame, state: FitState) -> None:
    for col in USER_CAT_COLS:
        vc = df[col].astype(str).value_counts()
        keep = sorted(vc[vc >= RARE_MIN_COUNT].index.tolist())
        state.onehot_keep[col] = keep
        # always reserve an "Other" bucket so unseen / rare levels have a home
        cols = [f"{col}={c}" for c in keep] + [f"{col}={OTHER}"]
        state.onehot_cols[col] = cols


def _onehot_transform(df: pd.DataFrame, state: FitState) -> pd.DataFrame:
    out = {}
    for col in USER_CAT_COLS:
        keep = set(state.onehot_keep[col])
        s = df[col].astype(str).where(df[col].astype(str).isin(keep), OTHER)
        for target_col in state.onehot_cols[col]:
            cat = target_col.split("=", 1)[1]
            out[target_col] = (s == cat).astype(int)
    return pd.DataFrame(out, index=df.index)


# --------------------------------------------------------------------------- #
# Assemble one split                                                           #
# --------------------------------------------------------------------------- #
def _build_raw_features(users: pd.DataFrame, tx_all: pd.DataFrame) -> pd.DataFrame:
    """User + transaction features merged, BEFORE imputation / one-hot."""
    u = engineer_user_features(users)
    t = engineer_txn_features(pd.Index(u[ID_COL].unique()), tx_all)

    df = u.merge(t, left_on=ID_COL, right_index=True, how="left")
    df["has_valid_txn"] = df["amt_mean"].notna().astype(int)
    return df


def fit(users_train: pd.DataFrame, tx_all: pd.DataFrame) -> FitState:
    state = FitState()
    df = _build_raw_features(users_train, tx_all)
    _onehot_fit(df, state)
    for col in TXN_MEDIAN_COLS:
        state.medians[col] = float(df[col].median())
    return state


def transform(users: pd.DataFrame, tx_all: pd.DataFrame, state: FitState) -> pd.DataFrame:
    df = _build_raw_features(users, tx_all)

    # impute (medians fit on train; shares/counts/crypto absence == 0)
    for col in TXN_MEDIAN_COLS:
        df[col] = df[col].fillna(state.medians[col])
    for col in TXN_SHARE_COLS + TXN_ZERO_COLS + ["ever_crypto"]:
        df[col] = df[col].fillna(0)

    # one-hot categoricals using the train column space
    dummies = _onehot_transform(df, state)

    numeric = (
        USER_NUM_COLS
        + ["amt_mean", "max_burst_24", "median_gap_h", "night_frac",
           "minos_share", "cashout_share", "manu_share", "ever_crypto",
           "has_valid_txn"]
    )
    cleaned = pd.concat(
        [df[[ID_COL]], df[numeric], dummies, df[[TARGET]].astype(int)], axis=1
    )
    return cleaned


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def main() -> None:
    tx_all = load_transactions()
    users = {name: load_users(path) for name, path in SPLITS.items()}

    # FIT ON TRAIN ONLY
    state = fit(users["train"], tx_all)

    feature_cols = None
    for name in SPLITS:
        cleaned = transform(users[name], tx_all, state)
        cleaned.to_csv(OUT[name], index=False)

        # integrity checks
        assert cleaned[TARGET].notna().all(), f"{name}: NaN target"
        assert not cleaned.drop(columns=[ID_COL]).isna().any().any(), \
            f"{name}: residual NaN in features"
        if feature_cols is None:
            feature_cols = list(cleaned.columns)
        else:
            assert list(cleaned.columns) == feature_cols, \
                f"{name}: column mismatch vs train (alignment broken)"

        print(f"{name:5s} -> {OUT[name].name}  shape={cleaned.shape}  "
              f"fraud_rate={cleaned[TARGET].mean():.4f}")

    print(f"\n{len(feature_cols) - 2} feature columns (excl. {ID_COL} & {TARGET}).")


if __name__ == "__main__":
    main()
