# 230P: Trading News Mispricing, Net of Costs

**Objective.** Find and monetize temporary mispricing after news, maximizing
out-of-sample risk-adjusted profit after realistic execution costs and capital
limits. Only results on news published **after the LLM's training cutoff**
count. Model complexity is justified only by its added net profit.

Research plan: see the team's 230P Research Plan doc. This repo implements it.

## Architecture in one picture

Data flows strictly left to right. Each arrow is a typed table defined in
[`src/newsalpha/schemas.py`](src/newsalpha/schemas.py); each box is one package.

```mermaid
flowchart LR
    subgraph S1["1-2 data"]
        SRC["sources<br/>Alpaca news, bars, NBBO<br/>Databento L2 sample<br/>synthetic world"]
        CLEAN["clean<br/>dedupe, revised bodies"]
    end
    ALIGN["3 align<br/>event minute tau<br/>point-in-time QuoteBook"]
    EXTRACT["4 extraction<br/>rules / dictionary / FinBERT<br/>LLM (+RAG) / probe<br/>surprise computed in code"]
    SIGNALS["4b signals<br/>novelty vs prior news<br/>cross-model disagreement"]
    PANEL["5 features<br/>event x delay x horizon<br/>reaction, quotes, volume"]
    MODEL["6 models<br/>walk-forward + purge<br/>gap model per fold"]
    TRADE["7a trading<br/>edge = forecast - cost<br/>size, hedge, bid/ask fills"]
    EVAL["7b evaluation<br/>choose on validation<br/>score test once"]

    SRC -->|ARTICLES| CLEAN -->|ARTICLES| ALIGN
    SRC -->|MINUTE_BARS, QUOTES| PANEL
    CLEAN -->|ARTICLES| EXTRACT
    CLEAN -->|ARTICLES| SIGNALS
    SIGNALS -->|RAG context| EXTRACT
    EXTRACT -->|EXTRACTIONS| SIGNALS
    ALIGN -->|EVENTS| PANEL
    EXTRACT -->|EXTRACTIONS| PANEL
    SIGNALS -->|SIGNALS| PANEL
    PANEL -->|PANEL| MODEL -->|PREDICTIONS| TRADE -->|TRADES, daily P&L| EVAL
```

The whole run is [`src/newsalpha/pipeline.py`](src/newsalpha/pipeline.py),
one call per stage. Read it first.

## Stages

| # | Stage | Package | Input → output | Key rule |
|---|---|---|---|---|
| 1 | Load | `data/sources` | vendor APIs → ARTICLES, MINUTE_BARS, QUOTES | Quotes are minute snapshots stamped at minute **end** |
| 2 | Clean | `data/clean.py` | ARTICLES → ARTICLES | Bodies revised > 60 min after creation are unusable |
| 3 | Align | `align.py`, `calendar.py` | ARTICLES → EVENTS | tau = first full minute after `created_at`; outside the session → next open |
| 4 | Extract | `extraction/` | ARTICLES → EXTRACTIONS | The LLM reads numbers; code computes surprises; cached by text + context hash |
| 4b | Signals | `signals/` | ARTICLES, EXTRACTIONS → SIGNALS | Retrieval uses only the firm's news strictly before the article |
| 5 | Features | `features/panel.py` | EVENTS × delays × horizons → PANEL | Features use data ≤ entry time only |
| 6 | Predict | `models/walkforward.py` | PANEL → PREDICTIONS | Monthly walk-forward; train labels never overlap test; gap fitted per fold |
| 7 | Trade + evaluate | `trading/`, `evaluation/` | PREDICTIONS → TRADES → report | Edge = forecast − cost; trade only if edge > κ·σ̂; profit metrics first |

## Repository layout

```
configs/                 one YAML = one fully specified run (hash keys every artefact)
  synthetic.yaml         runs with no API keys; CI integration test
  alpaca_llm.yaml        real-data template (Alpaca + vLLM on the GPU server)
src/newsalpha/
  config.py              typed config (pydantic)
  schemas.py             the data contracts between stages
  calendar.py            NYSE sessions, event minute, horizon exits
  align.py               ARTICLES -> EVENTS, point-in-time QuoteBook
  data/
    sources/             alpaca.py, databento_src.py, synthetic.py
    storage.py           raw / interim / features / processed / runs (mirrors Drive)
    clean.py
  extraction/
    schema.py            RawExtraction (what the LLM fills) + finalize (surprises in code)
    rules.py             regex baseline, also the "simple rule" benchmark
    dictionary.py        Loughran-McDonald tone (T0)
    finbert.py           ProsusAI/finbert, batched (T1)
    llm.py               any OpenAI-compatible endpoint: vLLM, API teacher, LoRA student (T3/T6)
    probe.py             one-letter answer read from token probabilities (T4 confidence)
    prompts/             event_v1.md, event_v1_rag.md (adds prior news + novelty_llm),
                         earnings_v1.md (tone and outlook of a press release)
  signals/
    embed.py             hashing (offline) / sentence-transformers / embedding endpoint
    novelty.py           time-safe retrieval of prior news -> novelty features + RAG context (T5)
    disagreement.py      dispersion of scores across methods (T4)
  distill/
    dataset.py           training-period sample -> teacher labels -> chat JSONL (T6)
    train_lora.py        LoRA fine-tuning, answer-only loss
    evaluate.py          teacher vs student agreement per field
  features/
    panel.py             event x delay x horizon rows, features and labels
    gap.py               per-delay reaction gap, fitted on train folds only
  models/
    base.py              Ridge and LightGBM
    walkforward.py       out-of-sample predictions
  trading/
    costs.py             spread, impact, borrow, hedge
    rules.py             edge and the trade / no-trade decision
    sizing.py            edge / sigma^2 with capital and liquidity caps
    backtest.py          bid/ask fills, ETF hedge, P&L by exit day
  evaluation/
    splits.py            walk-forward with purging
    metrics.py           Sharpe, deflated Sharpe, drawdown, per-trade stats, rank IC
    report.py            select on validation, report test: headline, decay, capacity
  live/paper.py          paper-trading loop skeleton and latency log
  pipeline.py            the seven stages in order
  cli.py                 `newsalpha run --config ...`
tests/                   leakage, calendar, extraction, trading, metrics, end-to-end
docs/ARCHITECTURE.md     contracts, timing rules, extension points
.github/workflows/       ci.yml (every PR), extract.yml + train_eval.yml (GPU, manual)
```

## Quickstart

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"            # add ",ml" for FinBERT, embeddings, LoRA
pytest                                        # includes the no-look-ahead tests
newsalpha run --config configs/synthetic.yaml # full pipeline, no keys needed
cat data/runs/synthetic_demo_*/report.md
```

The synthetic world plants a known underreaction, so its numbers are large by
construction. They show the pipeline works, not that the strategy does.

## Signal-quality filters and distillation (B-tier)

| ID | What | Runs where | How to turn it on |
|---|---|---|---|
| T1 | FinBERT tone | CPU or GPU | `extraction.method: finbert`, or add to `signals.compare` |
| T4 | Cross-model disagreement | wherever the compared models run | list methods under `signals.compare` |
| T4 | Token-probability confidence | any endpoint with `logprobs` (vLLM) | `method: probe` with `model` and `base_url` |
| T5 | Novelty vs. the firm's prior 90 days | CPU (hashing, MiniLM) or GPU endpoint | `signals.novelty: true` |
| T5 | RAG prompt: prior news shown to the LLM | GPU (vLLM) | `extraction.rag: true` |
| T6 | Distilled student | GPU for training | see below |

Distillation on the GPU server:

```bash
newsalpha distill-data --config configs/alpaca_llm.yaml      # teacher labels, training period only
python -m newsalpha.distill.train_lora --base <student base model> \
    --data /data/230P/distill --out adapters/student_v1
vllm serve <student base model> --enable-lora --lora-modules student=adapters/student_v1
# set extraction.model: student, then:
newsalpha distill-eval --config configs/alpaca_llm.yaml      # field agreement on the val split
```

## Real data

1. Put keys in `.env` on the GPU server (never in the repo):
   `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`, `DATABENTO_API_KEY`, `NEWSALPHA_LLM_API_KEY`.
2. Serve a model: `vllm serve <model> --port 8000`.
3. Edit `configs/alpaca_llm.yaml`: set `model_cutoff` to the model's knowledge
   cutoff and keep `test_start` after it.
4. `newsalpha run --config configs/alpaca_llm.yaml`.

Run a few days first: the Alpaca adapter follows the public API docs but has
not yet been run against a live key.

## Real data, study 1: S&P 500 earnings releases (WRDS)

Post-release returns of quarterly earnings announcements, entered **in the
pre-market or after-hours session right after the release** (not at the next
open), with TAQ bid/ask prices and SPY hedging. Config:
[`configs/wrds_earnings.yaml`](configs/wrds_earnings.yaml).

| Piece | Source |
|---|---|
| Events | IBES quarterly EPS announcements of point-in-time S&P 500 members, 2018 – Aug 2026 |
| Release minute | earliest of IBES time and the 8-K Item 2.02 EDGAR acceptance, then moved to the first minute of the trade burst (`prep/earnings.calibrate_release`) |
| Quotes and trades | WRDS TAQ millisecond NBBO and trades, cut to the minutes needed (`prep/taq.py`), extended hours included |
| Daily data | CRSP daily (Compustat after 2025) from the Drive `raw/` folder |
| Numbers | IBES actual vs. consensus → SUE (three scalings) computed in code |

```bash
uv pip install -e ".[dev,wrds]"           # WRDS password in ~/.pgpass
export WRDS_USERNAME=... SEC_USER_AGENT="Name email@domain"
newsalpha prep-events --config configs/wrds_earnings.yaml   # minutes
newsalpha pull-taq    --config configs/wrds_earnings.yaml   # hours, resumable
newsalpha ablate      --config configs/wrds_earnings.yaml   # benchmark ladder
cat data/230P/runs/wrds_earnings_baseline_*/ablation.md
```

`data.root` points at a local copy of the Drive `230P/` folder (`raw/`,
`interim/`, ...); a symlink at `data/230P` is the simplest setup.

**Benchmark ladder** (`newsalpha ablate`, `evaluation/ablation.py`). Each block
in `model.blocks` runs on the same panel, folds and model class; only the
features change. The no-text rungs set the bar the LLM has to clear:

| Rung | Features |
|---|---|
| `B_drift` | only session, horizon and delay: the average post-release drift, no event information |
| `B0_price` | the market's own reaction since the release, pre-news drift, spread, quote activity, size, momentum, volatility, B/M |
| `B1_price_numbers` | + IBES surprises and the reaction they "deserve" (gap on SUE) |
| `B2_text_dictionary` | + the press release read by a dictionary (Loughran-McDonald tone, guidance phrases) |
| `B3_llm` | + the press release read by a local LLM (Qwen1.5-7B, weights 2024-03): P(Yes) to six questions |

Results of the full ladder, and the LLM reading and press-release texts behind it:
[`results/RESULTS.md`](results/RESULTS.md).

Reported per rung: rank IC (Newey-West t), the pre-registered strategy after
costs (entry 2 min after the release minute, exit at the close; long-short and
short-only), the validation-selected strategy scored once on test, the decay over
entry delays, and versus the previous rung the paired IC difference and a
spanning regression (intercept = value the previous rung lacked).

**LLM knowledge cutoff.** `eval.test_start` is set to 2024-04-01 so that a
model with a December-2023 cutoff plus a 3-month margin can be added later
on the same test period; any LLM rung must keep its cutoff before
`test_start`.

## Study 2: does reading the press release add anything? (text rung)

Why this design, from recent work:

| Finding | Source | What the pipeline does about it |
|---|---|---|
| Earnings numbers are priced within minutes; the language (calls, commentary) is priced by the next session | [Fast Numbers, Slow Language](https://arxiv.org/abs/2606.29734) | `align.entry_anchor: open` enters at the regular open; the ladder is run at the news and at the open |
| After-hours, spreads eat the post-release move for liquid names since 2016 | [Warp speed price moves](https://arxiv.org/abs/2601.08962) | Entry at the open avoids the widest spreads; fills stay at bid/ask |
| Press-release text is about as informative as the surprise for the announcement return, but priced by the open | [Extracting the Structure of Press Releases](https://arxiv.org/abs/2509.24254) | The text rung must beat B1 **after costs**, not just correlate with returns |
| Masking company names loses more information than look-ahead bias adds | [Anonymization and Information Loss](https://arxiv.org/abs/2511.15364) | No masking; the guard is a test window after the model's cutoff |

```bash
export SEC_USER_AGENT="Your Name your@email"
newsalpha pull-press --config configs/wrds_earnings_text.yaml --limit 20   # read a few texts first
newsalpha pull-press --config configs/wrds_earnings_text.yaml              # resumable
vllm serve <model> --port 8000
# both designs in one go: entry at the news and entry at the open
newsalpha compare --configs configs/wrds_earnings_text.yaml configs/wrds_earnings_text_open.yaml
```

`compare` runs each design's ladder (same as `ablate`), counts the trials of all designs
together for every deflated Sharpe, picks the winner by **validation** net Sharpe, and
writes `runs/compare_<a>_vs_<b>/comparison.md`. The winner's test result is the number to
quote; choosing by the test columns would be selection on the test set.

- **Text** (`data/prep/press_release.py`): Exhibit 99.1 of each matched 8-K, number tables
  removed (numbers already come from IBES).
- **Prompt** (`prompts/earnings_v1.md`): management tone and outlook direction, not the numbers.
- **Point-in-time text**: with `data.text_clock: filing`, a row entered before the 8-K reached
  EDGAR has no text features (`text_ready = 0`). `release` assumes a newswire feed.
- **Reading the result**: in `ablation.md`, B2_text versus B1 is the value of reading.

## Study 3 groundwork: earnings calls, clocks first

The team's call tables (17,472 calls, 2018-2026, with FinBERT tone already computed) sit
under `<data.root>` exactly as on Drive; `data/sources/calls.py` documents the files. Before
any call score is modelled, two checks run. Neither needs a GPU, an API key or quotes.

```bash
newsalpha clock-card --root data                 # -> data/runs/clock_card/clock_card.md
newsalpha reliability --extractions gpt=a.parquet claude=b.parquet --out data/runs/reliability
```

**Clock card** (`evaluation/clocks.py`). A score read from a whole call cannot exist before
the call ends, so each call gets three returns to the same end price: from the previous
close (L), from the first bar after the call starts (S) and from the first bar after it
ends plus an allowance (A, default 15 minutes). The card reports how many calls change
sign or quintile between S and A, how that moves with the allowance (0 to 120 minutes), and
for each score (FinBERT tone of prepared remarks, answers and questions; SUE) the slope on
each piece of the return. Only the slope on the part after the call, `b_A`, is something a
reader of the whole call could act on; it comes with a firm-resampled interval. Prices are
trade bars, so this is an association, not a backtest: no costs, no fills.

**Reliability** (`evaluation/reliability.py`). A field that changes with the model that
produced it is partly a property of the model. Give the command the EXTRACTIONS tables of
two or more methods on the same articles; it prints, per field, the pairwise rank
correlation, the share of variance the methods have in common, exact agreement for
categorical fields and the share of articles where methods point in opposite directions
(written to `opposite.csv`: the set to read by hand).

Not done yet: calls are not wired into stages 5-7. The Drive data has minute trades but no
quotes, so trading costs for calls need a decision (TAQ pull, or a spread model) first.

## Calibrated trade filter (optional)

`trading.min_prob_profit: 0.55` replaces `kappa`: a trade is taken only if its edge survives
the error band that 55% of the model's comparable past out-of-sample forecasts stayed
within (`models/calibrate.py`). No track record yet means no trade. Sensible values are
0.50 to 0.60; 0.50 already removes a model's systematic over-forecasting. On the synthetic
world it raises hit rate and profit per trade as p rises, but is not better than a tuned
`kappa` at the same number of trades, so it stays off by default.

## Security

Keep this repository **private** while the GPU server is registered as a
self-hosted runner: on a public repo, a fork's pull request can run code on it.
GPU workflows are manual (`workflow_dispatch`) and only run once a runner with
labels `self-hosted, gpu` is registered.
