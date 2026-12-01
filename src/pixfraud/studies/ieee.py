"""Study 7: a second real dataset, large enough to trust: IEEE-CIS (OpenML 46858).

590,540 e-commerce card transactions (Vesta) over ~6 months, 20,663 frauds (3.5%), 450+ columns.
The ULB benchmark had only 75 test frauds; here the chronological test set has ~4,000.

Questions, all on a chronological 70/10/20 split (TransactionDT order):
  1. Does the recipe hold? Logistic regression vs LightGBM vs LightGBM weighted by amount at risk.
  2. The project's core bet is point-in-time behavioral features (velocity, amount vs habit, time since
     last payment). Do the same kind of features, built per card with no look-ahead, add anything on
     real labels on top of 450 engineered columns?
  3. How much does a random split flatter the model compared with a time split?

Fraud is 3.5% of traffic here (vs 0.4% in the Pix simulation), so recall is reported at 1% and 5%
alert budgets. Logistic regression is fit on a 150k-row sample of train to keep memory low.
"""

from __future__ import annotations

import gc

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pixfraud.studies.common import DATA, dump, ms

BUDGETS = (0.01, 0.05)
CARD = ["card1", "card2", "card3", "card5", "addr1"]
HISTORY = [
    "card_n_prev",
    "card_secs_since_prev_log",
    "card_amt_vs_mean",
    "card_amt_vs_max",
    "card_n_prev_24h",
    "card_n_emaildomains_prev",
]


def load(path=None) -> pd.DataFrame:
    df = pd.read_parquet(path or DATA / "raw" / "ieee_cis.parquet")
    df["isFraud"] = df["isFraud"].astype(float).astype(int)
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    for c in df.columns:
        if c == "isFraud" or pd.api.types.is_numeric_dtype(df[c]):
            continue
        num = pd.to_numeric(df[c], errors="coerce")
        if num.notna().sum() >= 0.99 * df[c].notna().sum():
            df[c] = num
        else:
            df[c] = df[c].astype("category")
    # float32 halves the frame (~1 GB instead of ~2 GB); nothing here needs double precision
    f64 = [c for c in df.columns if df[c].dtype == np.float64 and c != "TransactionDT"]
    df[f64] = df[f64].astype(np.float32)
    return df


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Per-card history known strictly before each transaction (rows are in time order)."""
    card = df[CARD].astype("string").fillna("na").agg("|".join, axis=1)
    g = df.groupby(card, sort=False)
    t, amt = df.TransactionDT.astype(float), df.TransactionAmt.astype(float)
    out = pd.DataFrame(index=df.index)
    out["card_n_prev"] = g.cumcount()
    prev_t = g.TransactionDT.shift(1)
    out["card_secs_since_prev_log"] = np.log1p(t - prev_t)
    prev_sum = g.TransactionAmt.cumsum() - amt
    out["card_amt_vs_mean"] = np.where(
        out.card_n_prev > 0, amt / (prev_sum / out.card_n_prev.clip(lower=1)), np.nan
    )
    prev_max = g.TransactionAmt.cummax().groupby(card).shift(1)
    out["card_amt_vs_max"] = amt / prev_max
    # transactions of the same card in the previous 24h (sorted by card, then time)
    codes = pd.factorize(card)[0].astype(np.float64)
    tt = t.to_numpy()
    order = np.lexsort((tt, codes))
    key = codes[order] * 1e9 + tt[order]
    left = np.searchsorted(key, key - 86_400, side="left")
    n24 = np.empty(len(df))
    n24[order] = np.arange(len(df)) - left
    out["card_n_prev_24h"] = n24
    em = df.P_emaildomain.astype("string").fillna("na")
    first = ~pd.Series(list(zip(card, em))).duplicated()
    out["card_n_emaildomains_prev"] = first.groupby(card.to_numpy()).cumsum().to_numpy() - first.to_numpy()
    return pd.concat([df, out], axis=1)


def _metrics(y, amt, s) -> dict:
    out = {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s))}
    order = np.argsort(-s)
    for b in BUDGETS:
        top = order[: int(b * len(y))]
        out[f"recall_at_{b:.0%}_alerts"] = float(y[top].sum() / y.sum())
        out[f"value_recall_at_{b:.0%}_alerts"] = float((amt * y)[top].sum() / (amt * y).sum())
    return out


def _lgbm(tr, va, te, feats, seed, weight=None):
    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_child_samples": 100,
        "feature_fraction": 0.5,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "metric": "average_precision",
        "verbose": -1,
        "seed": seed,
        "num_threads": 6,
        "max_cat_to_onehot": 8,
        "cat_smooth": 50,
    }
    dtr = lgb.Dataset(tr[feats], tr.isFraud, weight=weight)
    dva = lgb.Dataset(va[feats], va.isFraud, reference=dtr)
    m = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return m.predict(te[feats]), m


def _split(df, order=None):
    n = len(df)
    idx = np.arange(n) if order is None else order
    a, b = int(0.7 * n), int(0.8 * n)
    return df.iloc[idx[:a]], df.iloc[idx[a:b]], df.iloc[idx[b:]]


def run(seeds=(1, 2, 3)) -> dict:
    df = add_history(load())
    base = [c for c in df.columns if c not in ("isFraud", "TransactionID", "TransactionDT", *HISTORY)]
    tr, va, te = _split(df)
    y_te, a_te = te.isFraud.to_numpy(), te.TransactionAmt.to_numpy()
    out: dict = {
        "dataset": "IEEE-CIS Fraud Detection (OpenML 46858), chronological 70/10/20 split by TransactionDT",
        "rows": {"train": len(tr), "valid": len(va), "test": len(te)},
        "test_frauds": int(y_te.sum()),
        "fraud_rate": float(df.isFraud.mean()),
    }
    num = [c for c in base if pd.api.types.is_numeric_dtype(df[c])]
    lr = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500, C=0.1)
    )
    # a 150k-row sample is plenty for a linear baseline and keeps the imputed float64 copy small
    sub = tr.sample(min(len(tr), 150_000), random_state=0)
    lr.fit(sub[num], sub.isFraud)
    out["logistic_regression"] = _metrics(y_te, a_te, lr.predict_proba(te[num])[:, 1])
    del lr, sub

    w = np.where(tr.isFraud == 1, 1 + np.log1p(tr.TransactionAmt.to_numpy()), 1.0)
    variants = {
        "lightgbm": (base, None),
        "lightgbm_amount_weighted": (base, w),
        "lightgbm + card history": (base + HISTORY, None),
    }
    for name, (feats, weight) in variants.items():
        runs = []
        for s in seeds:
            score, m = _lgbm(tr, va, te, feats, s, weight)
            runs.append(_metrics(y_te, a_te, score))
            if name == "lightgbm + card history" and s == seeds[0]:
                imp = pd.Series(m.feature_importance("gain"), index=feats)
                out["history_gain_share"] = float(imp[HISTORY].sum() / imp.sum())
                out["history_gain_rank"] = {f: int((imp.rank(ascending=False))[f]) for f in HISTORY}
        out[name] = {k: ms([r[k] for r in runs]) for k in runs[0]}

    # random split: same model, rows shuffled (what a careless benchmark reports)
    del tr, va, te
    gc.collect()
    rng = np.random.default_rng(0)
    rtr, rva, rte = _split(df, rng.permutation(len(df)))
    score, _ = _lgbm(rtr, rva, rte, base, seeds[0])
    out["lightgbm_random_split (optimistic)"] = _metrics(
        rte.isFraud.to_numpy(), rte.TransactionAmt.to_numpy(), score
    )
    dump(out, "ieee")
    return out
