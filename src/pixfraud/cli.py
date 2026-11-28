"""pixfraud CLI: simulate -> features -> experiments -> artifacts.

pixfraud pipeline     simulate the Pix stream, build features, run experiments, save the model
pixfraud benchmark    the same model recipe on real card-fraud data (ULB, OpenML 1597)
pixfraud serve-bench  latency of the scoring API under load
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path.cwd()
DATA, ART, REP = ROOT / "data", ROOT / "artifacts", ROOT / "reports"


def _dump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def cmd_pipeline(args) -> None:
    from pixfraud.features.build import build_features
    from pixfraud.models.train import run
    from pixfraud.sim.config import SimConfig
    from pixfraud.sim.simulator import simulate

    t0 = time.time()
    cfg = SimConfig(seed=args.seed, n_customers=args.customers)
    if args.aged_before is not None:  # ablation: mule tactics never seen before the drift
        cfg = replace(cfg, p_aged_mule_before_drift=args.aged_before)
    tag = f"seed{args.seed}" + (f"_aged{args.aged_before}" if args.aged_before is not None else "")
    sim = simulate(cfg)
    df, state = build_features(sim)
    (DATA / "processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA / "processed" / f"features_{tag}.parquet", index=False)
    t1 = time.time()
    res = run(df)
    if not args.no_save:  # the serving artifacts come from the main run
        ART.mkdir(exist_ok=True)
        res["_models"]["matured"].save_model(str(ART / "model.txt"))
        pol = res["policy_test"]["matured"]
        _dump({"t_step": pol["t_step"], "t_block": pol["t_block"]}, ART / "policy.json")
        with open(ART / "sim.pkl", "wb") as f:
            pickle.dump(sim, f)
    public = {k: v for k, v in res.items() if not k.startswith("_")}
    public["seed"] = args.seed
    public["p_aged_mule_before_drift"] = cfg.p_aged_mule_before_drift
    public["timing_s"] = {
        "simulate_and_features": round(t1 - t0, 1),
        "experiments": round(time.time() - t1, 1),
    }
    public["stream_size"] = int(len(sim.transactions))
    _dump(public, REP / f"pipeline_{tag}.json")
    print(json.dumps(public, indent=2, default=float))


def cmd_benchmark(args) -> None:
    from pixfraud.models.benchmark import run_ulb

    res = run_ulb(DATA / "raw" / "creditcard_ulb.parquet")
    _dump(res, REP / "benchmark_ulb.json")
    print(json.dumps(res, indent=2))


def cmd_serve_bench(args) -> None:
    from pixfraud.serving.bench import run_bench

    res = run_bench(ART, n=args.n)
    _dump(res, REP / "serving_latency.json")
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="pixfraud")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pipeline")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--customers", type=int, default=40_000)
    p.add_argument("--aged-before", type=float, default=None)
    p.add_argument("--no-save", action="store_true")
    p.set_defaults(fn=cmd_pipeline)
    b = sub.add_parser("benchmark")
    b.set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("serve-bench")
    s.add_argument("--n", type=int, default=3000)
    s.set_defaults(fn=cmd_serve_bench)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
