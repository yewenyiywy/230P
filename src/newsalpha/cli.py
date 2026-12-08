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
    pt = sub.add_parser("pull-taq", help="wrds_earnings: pull TAQ windows (resumable)")
    pt.add_argument("--config", required=True)
    pt.add_argument("--workers", type=int, default=4)
    tx = sub.add_parser("prep-text", help="wrds_earnings: press releases + dictionary features")
    tx.add_argument("--config", required=True)
    tx.add_argument("--no-download", action="store_true", help="only use cached EDGAR filings")
    tx.add_argument("--workers", type=int, default=4)
    rl = sub.add_parser("read-llm", help="wrds_earnings: LLM reads every press release (resumable)")
    rl.add_argument("--config", required=True)
    rl.add_argument("--limit", type=int, default=None, help="read at most N new releases")
    rl.add_argument(
        "--panel", default=None, help="only events in this panel parquet (tradable ones)"
    )
    rl.add_argument(
        "--calls", default=None, metavar="TURNS_DIR",
        help="read the prepared remarks of earnings calls (interim/turns_clean) instead of press releases",
    )  # fmt: skip
    rl.add_argument(
        "--years", type=int, nargs="+", default=None, help="with --calls: only these years"
    )
    rl.add_argument(
        "--max-chars", type=int, default=None, help="characters of narrative read per document"
    )
    cd = sub.add_parser(
        "call-dictionary",
        help="earnings calls: Loughran-McDonald word counts per call and speaker group",
    )
    cd.add_argument("--turns", required=True, help="interim/turns_clean (year=YYYY.parquet files)")
    cd.add_argument(
        "--out", required=True, help="parquet to write: transcriptid, group, pos, neg, tok, sent"
    )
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
    elif args.cmd == "pull-taq":
        import pandas as pd

        from newsalpha.data.prep import taq

        cfg = load_config(args.config)
        ev = pd.read_parquet(f"{cfg.data.root}/interim/earnings_events.parquet")
        ev = ev[ev["session"] != "non_trading_day"]
        req = taq.build_requests(ev, cfg.data.benchmark)
        print(taq.pull(req, f"{cfg.data.root}/raw/taq", workers=args.workers))
    elif args.cmd == "prep-text":
        from newsalpha.data.prep.press_release_part1 import build_press_releases
        from newsalpha.extraction.earnings_text import build_dictionary_features

        cfg = load_config(args.config)
        pr = build_press_releases(
            cfg.data.root, cfg.data.edgar_dirs, args.workers, download=not args.no_download
        )
        build_dictionary_features(cfg.data.root)
        print(f"{len(pr)} press releases; dictionary features -> interim/text_dictionary.parquet")
    elif args.cmd == "read-llm":
        import pandas as pd

        from newsalpha.extraction.earnings_text import EarningsLLM, run_llm

        cfg = load_config(args.config)
        t = cfg.text_llm
        if not t.model or not t.released:
            raise SystemExit("text_llm.model and text_llm.released are required")
        if pd.Timestamp(t.released) >= pd.Timestamp(cfg.eval.test_start):
            raise SystemExit(
                f"text_llm.released {t.released} is not before eval.test_start "
                f"{cfg.eval.test_start}: the model may have seen the test period"
            )
        llm = EarningsLLM(
            t.base_url, t.model, t.prompt_version, max_tokens=t.max_tokens, fields=t.fields,
            source="call" if args.calls else "release",
            max_chars=args.max_chars or (12000 if args.calls else 5000),
        )  # fmt: skip
        ids, texts = None, None
        if args.panel:
            ids = pd.read_parquet(args.panel, columns=["event_id"])["event_id"]
            ids = ids.str.rsplit(":", n=1).str[0].unique().tolist()
        if args.calls:
            from newsalpha.extraction.call_text import prepared_text

            texts = prepared_text(args.calls, args.years)
        out = run_llm(cfg.data.root, llm, limit=args.limit, event_ids=ids, texts=texts)
        print(f"{len(out)} events with LLM features -> interim/text_llm_{llm.version}.parquet")
    elif args.cmd == "call-dictionary":
        from newsalpha.extraction.call_text import dictionary_counts

        out = dictionary_counts(args.turns)
        out.to_parquet(args.out, index=False)
        print(f"{out['transcriptid'].nunique()} calls -> {args.out}")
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
