"""Command line: `newsalpha run --config configs/synthetic.yaml`."""

from __future__ import annotations

import argparse
import json
import logging

from newsalpha.config import load_config
from newsalpha.pipeline import (
    distill_data,
    distill_eval,
    run,
    run_ablation,
    run_comparison,
    run_extraction,
)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="newsalpha")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the full pipeline for one config")
    r.add_argument("--config", required=True)
    r.add_argument("--out", default=None, help="runs directory (default <data.root>/runs)")
    r.add_argument("--rebuild-panel", action="store_true", help="ignore the cached panel")
    a = sub.add_parser("ablate", help="benchmark ladder: model.blocks on identical folds")
    a.add_argument("--config", required=True)
    a.add_argument("--out", default=None)
    a.add_argument("--rebuild-panel", action="store_true")
    cp = sub.add_parser(
        "compare", help="run several ladders and compare them; winner by validation"
    )
    cp.add_argument("--configs", nargs="+", required=True)
    cp.add_argument("--out", default=None)
    cp.add_argument("--rebuild-panel", action="store_true")
    pe = sub.add_parser("prep-events", help="wrds_earnings: build interim/earnings_events")
    pe.add_argument("--config", required=True)
    pe.add_argument("--refresh", action="store_true", help="re-pull cached WRDS/EDGAR tables")
    pp = sub.add_parser("pull-press", help="wrds_earnings: 8-K press-release text from EDGAR")
    pp.add_argument("--config", required=True)
    pp.add_argument("--limit", type=int, default=None, help="pull only the first N events")
    pt = sub.add_parser("pull-taq", help="wrds_earnings: pull TAQ windows (resumable)")
    pt.add_argument("--config", required=True)
    pt.add_argument("--workers", type=int, default=4)
    e = sub.add_parser(
        "extract", help="stages 1-4 only: load, clean, align, extract (warms the cache)"
    )
    e.add_argument("--config", required=True)
    dd = sub.add_parser("distill-data", help="T6: teacher-label a training-period sample -> JSONL")
    dd.add_argument("--config", required=True)
    de = sub.add_parser("distill-eval", help="T6: student (extraction) vs teacher on the val split")
    de.add_argument("--config", required=True)
    cc = sub.add_parser(
        "clock-card",
        help="earnings calls: returns from three clocks and where a score's association sits",
    )
    cc.add_argument("--root", required=True, help="data root holding raw/calls.parquet etc.")
    cc.add_argument("--out", default=None)
    cc.add_argument("--allowance", type=float, default=15, help="minutes after the call ends")
    rl = sub.add_parser(
        "reliability", help="do two or more extraction methods agree field by field?"
    )
    rl.add_argument("--extractions", nargs="+", required=True, metavar="NAME=PARQUET")
    rl.add_argument("--out", default=None, help="directory for reliability.csv and opposite.csv")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.cmd == "run":
        report = run(load_config(args.config), args.out, rebuild_panel=args.rebuild_panel)
        print(
            json.dumps(
                {k: report[k] for k in ("selected", "headline_test", "run_dir")},
                indent=2,
                default=str,
            )
        )
    elif args.cmd == "ablate":
        res = run_ablation(load_config(args.config), args.out, rebuild_panel=args.rebuild_panel)
        print(f"ladder written to {res['run_dir']}/ablation.md")
    elif args.cmd == "compare":
        cmp_res = run_comparison(
            [load_config(c) for c in args.configs], args.out, rebuild_panel=args.rebuild_panel
        )
        print(f"comparison written to {cmp_res['run_dir']}/comparison.md")
    elif args.cmd == "prep-events":
        from newsalpha.data.prep.earnings import build_earnings_events

        cfg = load_config(args.config)
        ev = build_earnings_events(
            cfg.data.root, cfg.data.events_start, cfg.data.events_end, refresh=args.refresh
        )
        print(f"{len(ev)} earnings events -> {cfg.data.root}/interim/earnings_events.parquet")
    elif args.cmd == "pull-press":
        from newsalpha.data.prep.press_release import fetch_press_releases

        cfg = load_config(args.config)
        pr = fetch_press_releases(cfg.data.root, limit=args.limit)
        n_text = int((pr["text"].str.len() > 0).sum())
        print(f"{len(pr)} events checked, {n_text} with press-release text")
    elif args.cmd == "pull-taq":
        import pandas as pd

        from newsalpha.data.prep import taq

        cfg = load_config(args.config)
        ev = pd.read_parquet(f"{cfg.data.root}/interim/earnings_events.parquet")
        ev = ev[ev["session"] != "non_trading_day"]
        req = taq.build_requests(ev, cfg.data.benchmark)
        print(taq.pull(req, f"{cfg.data.root}/raw/taq", workers=args.workers))
    elif args.cmd == "extract":
        _, _, events, extractions, signals = run_extraction(load_config(args.config))
        print(
            f"{len(events)} events, {len(extractions)} articles extracted, signals {list(signals.columns)}"
        )
    elif args.cmd == "clock-card":
        from newsalpha.evaluation.clocks import run_clock_card

        print(f"clock card written to {run_clock_card(args.root, args.out, args.allowance)}")
    elif args.cmd == "reliability":
        from pathlib import Path

        import pandas as pd

        from newsalpha.evaluation.reliability import opposite_cases, reliability_table

        ext = {n: pd.read_parquet(f) for n, f in (a.split("=", 1) for a in args.extractions)}
        table = reliability_table(ext)
        print(table.to_string(index=False))
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            table.to_csv(Path(args.out) / "reliability.csv", index=False)
            opposite_cases(ext).to_csv(Path(args.out) / "opposite.csv", index=False)
    elif args.cmd == "distill-data":
        print(json.dumps(distill_data(load_config(args.config)), indent=2))
    elif args.cmd == "distill-eval":
        print(distill_eval(load_config(args.config)).to_string(index=False))


if __name__ == "__main__":
    main()
