"""Command-line entry point.

    python -m licenseguard.cli generate --accounts 500
    python -m licenseguard.cli run
    python -m licenseguard.cli feedback
    python -m licenseguard.cli evaluate
    python -m licenseguard.cli demo          # all of the above, then a second (supervised) run
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

from . import db  # noqa: E402
from .feedback import simulate_analyst_review  # noqa: E402
from .generator.synthetic import generate_world  # noqa: E402
from .pipeline import run_pipeline  # noqa: E402


def cmd_generate(args) -> None:
    t = time.time()
    engine = db.init_db(drop=True)
    print(f"Generating {args.accounts} accounts over {args.days} days (seed {args.seed})...")
    world = generate_world(n_accounts=args.accounts, days=args.days, seed=args.seed)
    print(f"  {len(world.events):,} events generated in {time.time() - t:.0f}s; writing to database...")
    db.write_df(world.accounts, "accounts", engine)
    db.write_df(world.licenses, "licenses", engine)
    envs = world.environments.assign(created_at=world.as_of)
    db.write_df(envs, "environments", engine)
    db.write_df(world.events, "events", engine, chunksize=20000)
    print(f"Done in {time.time() - t:.0f}s. Database: {engine.url.render_as_string(hide_password=True)}")


def _print_summary(s: dict) -> None:
    m = s.get("metrics", {})
    print(f"\nRun {s['run_id']} ({s['phase']}, {s['labels']} labels): {s['alerts']} alerts from {s['accounts']} "
          f"accounts in {s['seconds']}s")
    print(f"  expected leakage ${s['expected_leakage']:,.0f} | recoverable ${s['recoverable']:,.0f} | "
          f"pipeline ${s['pipeline']:,.0f}")
    if m:
        print(f"  precision {m['precision']:.2f} | recall {m['recall']:.2f} | precision@{m['k']} "
              f"{m['precision_at_k']:.2f} | look-alike FP rate {m['false_positive_rate_lookalikes']:.2f} | "
              f"abuse personas caught {m['abuse_personas_caught']}/{m['abuse_personas_total']}")
        print("\n  persona               group       accounts  alerted")
        for r in sorted(m["per_persona"], key=lambda r: (r["group"], r["persona"])):
            print(f"  {r['persona']:<21} {r['group']:<11} {r['accounts']:>8}  {r['alerted']:>7}")


def cmd_run(args) -> None:
    db.init_db()
    _print_summary(run_pipeline(log_mlflow=not args.no_mlflow))


def cmd_feedback(args) -> None:
    print(json.dumps(simulate_analyst_review(top=args.top, random_quiet=args.quiet), indent=2))


def cmd_evaluate(args) -> None:
    df = db.read_df("SELECT metrics_json FROM runs ORDER BY created_at DESC, run_id DESC")
    if df.empty:
        print("No runs yet.")
        return
    _print_summary(json.loads(df.iloc[0]["metrics_json"]))


def cmd_demo(args) -> None:
    cmd_generate(args)
    print("\n== Run 1: rules + baselines + unsupervised ML + graph (no labels) ==")
    cmd_run(args)
    print("\n== Simulated analyst review of the queue ==")
    cmd_feedback(args)
    print("\n== Run 2: adds the supervised model trained on analyst labels ==")
    cmd_run(args)


def cmd_bootstrap(args) -> None:
    """Idempotent start-up used by Docker: build the demo only if no run exists yet."""
    db.init_db()
    if db.latest_run_id() is not None:
        print("Database already has detection runs; nothing to do.")
        return
    cmd_demo(args)


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="licenseguard", description="LicenseGuard AI command line")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "demo", "bootstrap"):
        sp = sub.add_parser(name)
        sp.add_argument("--accounts", type=int, default=500)
        sp.add_argument("--days", type=int, default=90)
        sp.add_argument("--seed", type=int, default=42)
        if name in ("demo", "bootstrap"):
            sp.add_argument("--top", type=int, default=60)
            sp.add_argument("--quiet", type=int, default=50)
            sp.add_argument("--no-mlflow", action="store_true")
    sp = sub.add_parser("run")
    sp.add_argument("--no-mlflow", action="store_true")
    sp = sub.add_parser("feedback")
    sp.add_argument("--top", type=int, default=60)
    sp.add_argument("--quiet", type=int, default=50)
    sub.add_parser("evaluate")
    sub.add_parser("init-db")
    args = p.parse_args()
    {"generate": cmd_generate, "run": cmd_run, "feedback": cmd_feedback, "evaluate": cmd_evaluate,
     "demo": cmd_demo, "bootstrap": cmd_bootstrap, "init-db": lambda a: db.init_db()}[args.cmd](args)


if __name__ == "__main__":
    main()
