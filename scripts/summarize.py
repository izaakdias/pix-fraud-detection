"""Aggregate the per-seed pipeline reports into reports/summary.json and draw the figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REP = Path("reports")
SEEDS = [7, 8, 9]


def ms(vals):
    return {"mean": round(float(np.mean(vals)), 3), "std": round(float(np.std(vals)), 3)}


def main() -> None:
    runs = [json.loads((REP / f"pipeline_seed{s}.json").read_text()) for s in SEEDS]
    summary: dict = {"seeds": SEEDS, "test_frauds": [r["test_fraud"] for r in runs]}
    summary["label_regimes"] = {
        reg: {m: ms([r["label_regimes"][reg][m] for r in runs]) for m in runs[0]["label_regimes"][reg]}
        for reg in runs[0]["label_regimes"]
    }
    summary["policy_test"] = {
        name: {
            m: ms([r["policy_test"][name][m] for r in runs])
            for m in ["share_of_loss_prevented", "net_brl", "legit_stepped_per_1k", "legit_blocked_per_1k"]
        }
        for name in runs[0]["policy_test"]
    }
    typ = runs[0]["recall_by_typology"]
    summary["recall_by_typology"] = {
        t: {
            p: ms(
                [
                    r["recall_by_typology"][t][p]
                    for r in runs
                    if r["recall_by_typology"][t][p] == r["recall_by_typology"][t][p]
                ]
            )
            for p in typ[t]
        }
        for t in typ
    }
    abl = REP / "pipeline_seed7_aged0.0.json"
    if abl.exists():
        a = json.loads(abl.read_text())
        summary["ablation_unseen_tactics"] = {
            "recall_by_typology": a["recall_by_typology"],
            "pr_auc_matured": a["label_regimes"]["matured"]["pr_auc"],
            "monitoring": a["monitoring"],
        }
    summary["monitoring_seed7"] = runs[0]["monitoring"]
    summary["top_features_seed7"] = runs[0]["top_features"]
    (REP / "summary.json").write_text(json.dumps(summary, indent=2))

    # figure 1: money vs friction
    fig, ax = plt.subplots(figsize=(6, 4))
    for r, s in zip(runs, SEEDS):
        sw = r["friction_sweep"]
        ax.plot(
            [x["legit_blocked_per_1k"] for x in sw],
            [100 * x["share_of_loss_prevented"] for x in sw],
            marker="o",
            alpha=0.8,
            label=f"seed {s}",
        )
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("good customers blocked per 1,000 payments (symlog)")
    ax.set_ylabel("fraud loss prevented (%)")
    ax.set_title("What each extra blocked customer buys")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REP / "friction_vs_loss.png", dpi=150)

    # figure 2: drift, seen vs unseen tactics
    if abl.exists():
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, rep in [("main (25% aged mules before drift)", runs[0]), ("ablation (0% before drift)", a)]:
            mon = [m for m in rep["monitoring"] if m["recall_truth"] is not None]
            ax.plot([m["days"] for m in mon], [m["recall_truth"] for m in mon], marker="o", label=name)
        ax.axvline(1.5, color="gray", ls="--", lw=1)
        ax.text(1.55, 0.05, "rings change tactics (day 50)", fontsize=8, color="gray")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("recall at the step-up threshold")
        ax.set_xlabel("test window (days)")
        ax.set_title("Drift: the model only adapts to tactics it has seen")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(REP / "drift_recall.png", dpi=150)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
