"""Study 4: fraud rings that react to the model.

In the main pipeline the rings change tactics on a fixed day. Real rings probe the bank: they see
which attacks go through and move toward those. Here that is a repeated game.

Each generation g is a fresh 60-day world:
  - before day 46 the rings use their current tactic mix m_g; the defender trains on that world
    (days 0-35, labels as known on day 42) and sets its alert threshold at 0.5% of validation traffic;
  - after day 46 the rings probe every tactic uniformly (at 2x the attack rate, so each tactic has
    enough attacks to measure). That gives the defender's catch rate against each tactic.
  - the rings then shift toward what paid: m_{g+1} ∝ (0.9 m_g + 0.1 uniform) · exp(η · payoff / max payoff),
    where payoff is the R$ per attack that got through without an alert. Tactics that evade alerts
    but move less money (mimic) are not automatically better for the ring.

Tactics (see simulator.TACTICS): baseline, aged_mule, slow, mimic, rat (remote access on the victim's
phone), combo. Two defenders are tracked:
  adaptive  retrained every generation on the world where the current mix was used
  static    the generation-0 model, which only ever saw baseline attacks
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pixfraud.features.build import build_features
from pixfraud.models.train import victim_rows
from pixfraud.sim.config import SimConfig
from pixfraud.sim.simulator import TACTICS, simulate
from pixfraud.studies.common import DAY, FEATURES, REP, TRAIN_END, VALID_END, dump, fit

PROBE_DAY = 46
GENERATIONS = 5
ETA = 4.0
EXPLORE = 0.1


def _world(g: int, mix: dict[str, float], customers: int) -> pd.DataFrame:
    cfg = SimConfig(
        seed=100 + g,
        n_customers=customers,
        drift_start_day=PROBE_DAY,
        tactics_before_drift=mix,
        tactics_after_drift={t: 1.0 for t in TACTICS},
        attack_scale_after_drift=2.0,
    )
    df, _ = build_features(simulate(cfg))
    return victim_rows(df)


def _defender(df: pd.DataFrame):
    d = (df.ts / DAY).to_numpy()
    tr, va = df[d < TRAIN_END], df[(d >= TRAIN_END) & (d < VALID_END)]
    y = (tr.report_ts <= VALID_END * DAY).to_numpy().astype(int)
    yv = (va.report_ts <= (VALID_END + 7) * DAY).to_numpy().astype(int)
    m = fit(tr, y, va, yv)
    thr = float(np.quantile(m.predict(va[FEATURES]), 0.995))
    return m, thr


def per_tactic(df: pd.DataFrame, model, thr: float) -> dict:
    """Catch rates and ring payoff per tactic on the probe period (uniform tactics)."""
    f = df[(df.is_fraud == 1) & (df.ts >= PROBE_DAY * DAY)].copy()
    f["flag"] = model.predict(f[FEATURES]) >= thr
    f["passed"] = np.where(f.flag, 0.0, f.amount)
    out = {}
    for t, g in f.groupby("tactic"):
        att = g.groupby("attack_id").agg(amount=("amount", "sum"), passed=("passed", "sum"))
        out[t] = {
            "attacks": int(len(att)),
            "recall": float(g.flag.mean()),
            "value_recall": float(1 - g.passed.sum() / g.amount.sum()),
            "attack_value_brl": float(att.amount.mean()),
            "payoff_per_attack_brl": float(att.passed.mean()),
        }
    return out


def _update(mix: dict[str, float], tac: dict) -> dict[str, float]:
    pay = np.array([tac[t]["payoff_per_attack_brl"] for t in TACTICS])
    prior = np.array([mix.get(t, 0.0) for t in TACTICS])
    prior = (1 - EXPLORE) * prior / prior.sum() + EXPLORE / len(TACTICS)
    w = prior * np.exp(ETA * pay / pay.max())
    return {t: round(float(x), 4) for t, x in zip(TACTICS, w / w.sum())}


def _expected(mix: dict[str, float], tac: dict, key: str) -> float:
    return float(sum(mix.get(t, 0.0) * tac[t][key] for t in TACTICS) / sum(mix.values()))


def run(generations: int = GENERATIONS, customers: int = 40_000) -> dict:
    mix: dict[str, float] = {"baseline": 1.0}
    gens, static = [], None
    for g in range(generations):
        df = _world(g, mix, customers)
        model, thr = _defender(df)
        if static is None:
            static = (model, thr)
        tac = per_tactic(df, model, thr)
        tac_static = per_tactic(df, *static)
        nxt = _update(mix, tac)
        gens.append(
            {
                "generation": g,
                "ring_mix_seen_in_training": mix,
                "per_tactic_adaptive_defender": tac,
                "per_tactic_static_defender": tac_static,
                "ring_mix_next": nxt,
                # value recall of the defender against the mix it trained on, and against the
                # rings' next move (before it can retrain)
                "adaptive_value_recall_vs_current_mix": _expected(mix, tac, "value_recall"),
                "adaptive_value_recall_vs_next_mix": _expected(nxt, tac, "value_recall"),
                "static_value_recall_vs_next_mix": _expected(nxt, tac_static, "value_recall"),
                "ring_payoff_per_attack_next_mix_brl": _expected(nxt, tac, "payoff_per_attack_brl"),
            }
        )
        mix = nxt
    out = {"question": "What happens when the rings adapt to the model?", "eta": ETA, "generations": gens}
    dump(out, "adaptive")
    _plot(gens)
    return out


def _plot(gens: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    g = [x["generation"] for x in gens]
    bottom = np.zeros(len(gens))
    for t in TACTICS:
        v = np.array([x["ring_mix_seen_in_training"].get(t, 0.0) for x in gens])
        v = v / np.array([sum(x["ring_mix_seen_in_training"].values()) for x in gens])
        axes[0].bar(g, v, bottom=bottom, label=t)
        bottom += v
    axes[0].set_title("Ring tactic mix by generation")
    axes[0].set_xlabel("generation")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].plot(
        g, [x["adaptive_value_recall_vs_next_mix"] for x in gens], marker="o", label="retrained each gen"
    )
    axes[1].plot(
        g, [x["static_value_recall_vs_next_mix"] for x in gens], marker="o", label="static (gen-0 model)"
    )
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(g)
    axes[1].set_title("Fraud R$ caught after the rings' next move")
    axes[1].set_xlabel("generation")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REP / "adaptive_rings.png", dpi=150)
