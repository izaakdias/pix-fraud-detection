"""Training and experiments on the simulated Pix stream.

Time split (days): train [0, 35) | valid [35, 42) | test [42, 60). Fraud rings drift at day 50.
The test set is always scored against ground truth. Training labels depend on the regime:

  oracle   every fraud is known instantly (impossible in production, an upper bound)
  naive    train on [0, 42) with the labels known on day 42: recent frauds look legit
  matured  train on [0, 35) with the labels known on day 42: a 7-day maturity window
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from pixfraud.features.online import FEATURES
from pixfraud.models.decision import Costs, evaluate_policy, tune_policy
from pixfraud.models.monitor import weekly_report

DAY = 86_400.0
TRAIN_END, VALID_END, TEST_END, CUTOFF = 35, 42, 60, 42
DRIFT_DAY = 50

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 7,
    "num_threads": 4,
}


def victim_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Outgoing payments of our bank's customers. Other banks' traffic only feeds the feature state."""
    return df[(df.payer_kind == "customer") & (df.payer_bank == 0)].reset_index(drop=True)


def split(df: pd.DataFrame):
    d = df.ts / DAY
    return df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)], df[(d >= VALID_END) & (d < TEST_END)]


def known_label(df: pd.DataFrame, at_day: float) -> np.ndarray:
    return (df.report_ts <= at_day * DAY).to_numpy().astype(int)


def rules_score(df: pd.DataFrame) -> np.ndarray:
    """A typical first-generation rule set, scaled to [0, 1] so it fits the same policy code."""
    s = (
        2.0 * (df.payee_reports_known > 0)
        + 2.0 * (df.device_reported_payers > 0)
        + 1.0 * ((df.device_new_for_payer == 1) & (df.amount > 500))
        + 1.0 * ((df.payee_new_for_payer == 1) & (df.payee_key_age_d_log < np.log1p(7)) & (df.amount > 300))
        + 0.5 * (df.amount_vs_payer_max > 3)
        + 0.5 * (df.payer_tx_1h >= 3)
    )
    return (s / 7.0).to_numpy()


def fit(train: pd.DataFrame, y: np.ndarray, valid: pd.DataFrame, yv: np.ndarray, rounds: int = 2000):
    dtr = lgb.Dataset(train[FEATURES], y, categorical_feature=["payee_key_type"], free_raw_data=False)
    dva = lgb.Dataset(valid[FEATURES], yv, reference=dtr)
    return lgb.train(
        {**PARAMS, "metric": "average_precision"},
        dtr,
        rounds,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )


def metrics(df: pd.DataFrame, score: np.ndarray) -> dict:
    y = df.is_fraud.to_numpy()
    order = np.argsort(-score)
    k = int(0.005 * len(df))  # alert budget: review 0.5% of payments
    top = order[:k]
    amt = df.amount.to_numpy()
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "recall_at_0.5pct_alerts": float(y[top].sum() / y.sum()),
        "value_recall_at_0.5pct_alerts": float((amt * y)[top].sum() / (amt * y).sum()),
        "precision_at_0.5pct_alerts": float(y[top].mean()),
    }


def recall_by_typology(df: pd.DataFrame, score: np.ndarray, threshold: float) -> pd.DataFrame:
    d = df.assign(
        flag=score >= threshold, period=np.where(df.ts / DAY < DRIFT_DAY, "before drift", "after drift")
    )
    f = d[d.is_fraud == 1]
    return (
        f.groupby(["typology", "period"])
        .flag.mean()
        .unstack()
        .reindex(columns=["before drift", "after drift"])
    )


def run(df_all: pd.DataFrame) -> dict:
    df = victim_rows(df_all)
    train, valid, test = split(df)
    trv = df[df.ts / DAY < VALID_END]
    out: dict = {"n": {"train": len(train), "valid": len(valid), "test": len(test)}}
    out["test_fraud"] = int(test.is_fraud.sum())
    out["label_coverage_at_cutoff"] = {
        "train_frauds_known": float(known_label(train[train.is_fraud == 1], CUTOFF).mean()),
        "last_week_frauds_known": float(known_label(valid[valid.is_fraud == 1], CUTOFF).mean()),
    }

    yv_matured = known_label(valid, VALID_END + 7)
    experiments = {
        "oracle": (train, train.is_fraud.to_numpy(), valid.is_fraud.to_numpy()),
        "matured": (train, known_label(train, CUTOFF), yv_matured),
    }
    models, scores = {}, {}
    for name, (tr, y, yv) in experiments.items():
        m = fit(tr, y, valid, yv)
        models[name] = m
        scores[name] = m.predict(test[FEATURES])
    # naive: train on everything up to the cutoff with labels known at the cutoff, no holdout tuning
    m_naive = lgb.train(
        PARAMS,
        lgb.Dataset(trv[FEATURES], known_label(trv, CUTOFF), categorical_feature=["payee_key_type"]),
        models["matured"].best_iteration or 300,
    )
    scores["naive"] = m_naive.predict(test[FEATURES])
    scores["rules"] = rules_score(test)

    out["label_regimes"] = {k: metrics(test, scores[k]) for k in ["rules", "naive", "matured", "oracle"]}

    # decision policy tuned on validation (labels as known a week later), evaluated on test truth
    costs = Costs()
    val_df = valid.assign(is_fraud=yv_matured)
    pol = {}
    for name, scorer in [
        ("rules", rules_score),
        ("matured", lambda d: models["matured"].predict(d[FEATURES])),
    ]:
        best = tune_policy(val_df, scorer(valid), costs)
        pol[name] = evaluate_policy(test, scores[name], best["t_step"], best["t_block"], costs)
    out["policy_test"] = pol

    best = models["matured"]
    imp = pd.Series(best.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    out["top_features"] = (imp / imp.sum()).head(10).round(3).to_dict()
    out["recall_by_typology"] = (
        recall_by_typology(test, scores["matured"], pol["matured"]["t_step"]).round(3).to_dict(orient="index")
    )
    # friction vs money: sweep a single block threshold
    sweep = []
    for q in [0.95, 0.98, 0.99, 0.995, 0.997, 0.998, 0.999, 0.9995]:
        t = float(np.quantile(scores["matured"], q))
        r = evaluate_policy(test, scores["matured"], t, t, costs)
        sweep.append(
            {
                "block_top_pct": round(100 * (1 - q), 2),
                **{k: r[k] for k in ["share_of_loss_prevented", "legit_blocked_per_1k", "net_brl"]},
            }
        )
    out["friction_sweep"] = sweep
    top = [f for f in out["top_features"]][:5]
    ref_score = best.predict(valid[FEATURES])
    out["monitoring"] = weekly_report(
        valid, ref_score, test, scores["matured"], pol["matured"]["t_step"], top
    )
    out["_models"] = models
    out["_test"] = test
    out["_scores"] = scores
    return out
