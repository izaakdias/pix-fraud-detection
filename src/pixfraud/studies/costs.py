"""Study 6: how robust is the R$ decision policy?

The policy (approve / step-up / block) is tuned on assumed costs: R$1 of friction per step-up, R$15 per
wrongly blocked customer, step-up effectiveness per scam type, 10% recovered through MED. Three questions:

  calibration   Is the score a probability? Trained on reported frauds only, a model learns
                P(reported fraud | x), not P(fraud | x). Calibrating on validation inherits the same
                bias unless the validation labels are mature. Measured: expected calibration error,
                Brier score, and predicted vs true fraud count on test.
  decision      With a calibrated probability, each payment can be decided by expected cost instead of
                two tuned thresholds. Does it make more money?
  regret        If the true costs differ from the assumed ones, how much R$ do the default-tuned
                thresholds leave on the table vs thresholds tuned on the true costs?
  label timing  The main pipeline tunes thresholds on validation labels as known 7 days after the
                validation week. At deploy time (day 42) only ~63% of that week's frauds are reported.
                Does that matter?
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from sklearn.isotonic import IsotonicRegression

from pixfraud.models.decision import Costs, evaluate_policy, tune_policy
from pixfraud.studies.common import (
    DAY,
    FEATURES,
    SEEDS,
    TRAIN_END,
    VALID_END,
    agg,
    dump,
    fit,
    load_victims,
    ms,
)

SCENARIOS = (
    [("friction_brl", v) for v in (0.25, 0.5, 2.0, 5.0)]
    + [("block_legit_brl", v) for v in (5.0, 50.0, 150.0)]
    + [("med_recovery", v) for v in (0.0, 0.3)]
    + [("stepup_social_engineering", v) for v in (0.05, 0.5)]
    + [("stepup_account_takeover", v) for v in (0.5,)]
)


def _costs(name: str, value: float) -> Costs:
    base = Costs()
    if name.startswith("stepup_"):
        stops = dict(base.stepup_stops)
        stops[name.removeprefix("stepup_")] = value
        return replace(base, stepup_stops=stops)
    return replace(base, **{name: value})


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error over equal-mass bins of the top 5% of scores (where decisions are)."""
    top = p >= np.quantile(p, 0.95)
    y, p = y[top], p[top]
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def expected_cost_policy(df, p, costs: Costs, stop_rate: float) -> dict:
    """Pick the action with the lowest expected cost for each payment, given a probability p."""
    loss = df.amount.to_numpy() * (1 - costs.med_recovery)
    c_approve = p * loss
    c_step = p * loss * (1 - stop_rate) + (1 - p) * costs.friction_brl
    c_block = (1 - p) * costs.block_legit_brl
    act = np.argmin(np.vstack([c_approve, c_step, c_block]), axis=0)
    # express as a score so evaluate_policy can price it: 0 approve, 1 step-up, 2 block
    return evaluate_policy(df, act.astype(float), 0.5, 1.5, costs)


def run_seed(seed: int) -> dict:
    df = load_victims(f"seed{seed}")
    d = (df.ts / DAY).to_numpy()
    tr, va, te = df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)], df[d >= VALID_END]
    y = (tr.report_ts <= VALID_END * DAY).to_numpy().astype(int)
    labels_va = {
        "known_at_deploy_day42": (va.report_ts <= VALID_END * DAY).to_numpy().astype(int),
        "known_day49 (main pipeline)": (va.report_ts <= (VALID_END + 7) * DAY).to_numpy().astype(int),
        "truth (upper bound)": va.is_fraud.to_numpy(),
    }
    model = fit(tr, y, va, labels_va["known_day49 (main pipeline)"])
    s_va, s_te = model.predict(va[FEATURES]), model.predict(te[FEATURES])
    y_te = te.is_fraud.to_numpy()
    costs = Costs()
    out: dict = {}

    # --- calibration
    cal = {
        "raw": {
            "ece_top5pct": ece(y_te, s_te),
            "brier": float(np.mean((s_te - y_te) ** 2)),
            "pred_over_true_frauds": float(s_te.sum() / y_te.sum()),
        }
    }
    probs, isos = {"raw": s_te}, {}
    for name, yv in labels_va.items():
        iso = IsotonicRegression(out_of_bounds="clip").fit(s_va, yv)
        isos[name] = iso
        p = iso.predict(s_te)
        probs[f"isotonic, {name}"] = p
        cal[f"isotonic, {name}"] = {
            "ece_top5pct": ece(y_te, p),
            "brier": float(np.mean((p - y_te) ** 2)),
            "pred_over_true_frauds": float(p.sum() / y_te.sum()),
        }
    out["calibration"] = cal

    # --- decision: thresholds vs expected cost
    va_known = va.assign(is_fraud=labels_va["known_day49 (main pipeline)"])
    f_va = va_known[va_known.is_fraud == 1]
    w = f_va.amount.to_numpy()
    stop_rate = float(np.sum(w * np.array([costs.stepup_stops.get(t, 0) for t in f_va.typology])) / w.sum())
    pol = tune_policy(va_known, s_va, costs)
    dec = {"grid_thresholds": evaluate_policy(te, s_te, pol["t_step"], pol["t_block"], costs)}
    # same two-threshold grid, but on expected loss (probability x amount) instead of the raw score:
    # separates "use the amount" from "use decision theory"
    iso49 = isos["known_day49 (main pipeline)"]
    el_va = iso49.predict(s_va) * va.amount.to_numpy()
    el_te = iso49.predict(s_te) * te.amount.to_numpy()
    pol_el = tune_policy(va_known, el_va, costs)
    dec["grid_thresholds_on_expected_loss"] = evaluate_policy(
        te, el_te, pol_el["t_step"], pol_el["t_block"], costs
    )
    for name in ["isotonic, known_day49 (main pipeline)", "isotonic, truth (upper bound)"]:
        dec[f"expected_cost, {name}"] = expected_cost_policy(te, probs[name], costs, stop_rate)
    out["decision"] = {
        k: {
            m: v[m]
            for m in ["net_brl", "share_of_loss_prevented", "legit_stepped_per_1k", "legit_blocked_per_1k"]
        }
        for k, v in dec.items()
    }

    # --- regret under misspecified costs
    reg = {}
    for name, value in SCENARIOS:
        true = _costs(name, value)
        best = tune_policy(va_known, s_va, true)
        r_true = evaluate_policy(te, s_te, best["t_step"], best["t_block"], true)
        r_def = evaluate_policy(te, s_te, pol["t_step"], pol["t_block"], true)
        reg[f"{name}={value}"] = {
            "net_brl_tuned_on_true_costs": r_true["net_brl"],
            "net_brl_default_thresholds": r_def["net_brl"],
            "regret_share": (r_true["net_brl"] - r_def["net_brl"]) / max(abs(r_true["net_brl"]), 1e-9),
            "t_step_moves_x": r_true["t_step"] / pol["t_step"],
            "t_block_moves_x": r_true["t_block"] / pol["t_block"],
        }
    out["regret"] = reg

    # --- which validation labels the thresholds are tuned on
    lt = {}
    for name, yv in labels_va.items():
        p = tune_policy(va.assign(is_fraud=yv), s_va, costs)
        r = evaluate_policy(te, s_te, p["t_step"], p["t_block"], costs)
        lt[name] = {m: r[m] for m in ["net_brl", "share_of_loss_prevented", "legit_blocked_per_1k"]}
    out["label_timing"] = lt
    return out


def run(seeds=SEEDS) -> dict:
    runs = {s: run_seed(s) for s in seeds}
    first = runs[seeds[0]]
    out = {
        "question": "How robust is the R$ decision policy to calibration and cost assumptions?",
        "calibration": {k: agg([runs[s]["calibration"][k] for s in seeds]) for k in first["calibration"]},
        "decision": {k: agg([runs[s]["decision"][k] for s in seeds]) for k in first["decision"]},
        "regret": {
            k: {m: ms([runs[s]["regret"][k][m] for s in seeds]) for m in first["regret"][k]}
            for k in first["regret"]
        },
        "label_timing": {k: agg([runs[s]["label_timing"][k] for s in seeds]) for k in first["label_timing"]},
        "per_seed": runs,
    }
    dump(out, "costs")
    return out
