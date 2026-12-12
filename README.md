# 230P: Does reading earnings news with an LLM make money after costs?

**Objective.** Find and monetize temporary mispricing after earnings news, maximizing
out-of-sample risk-adjusted profit after realistic execution costs. Only events **after the
language model's training cutoff** count. A more complex model is justified only by the net
profit it adds over the simpler one below it.

## Where we are

| Study | Question | Text read | Data | Status |
|---|---|---|---|---|
| 1 | Is there a tradable move after an earnings release, from prices and the surprise alone? | none | WRDS: IBES, TAQ quotes, CRSP | **Run** (2026-12-01). Shorts earn what shorting every release earns; longs lose; nothing survives the deflated Sharpe |
| 2 | Does reading the press release add profit on top of study 1? | 8-K Exhibit 99.1 | + SEC EDGAR | **Run** with a dictionary and one small local LLM: no. Three follow-up runs are configured |
| 3 | Does the earnings call add profit on top of studies 1-2? | call transcript | Drive: 17,472 calls, FinBERT tone, minute trades | **Run** as a research panel (Sanket) and audited: the change in call tone predicts the return to the next close; 56 bp per day once entry waits for a first transcript (72 bp and a Sharpe ratio of 1.5 at 10 bp cost in the test period), 35 bp if it waits for the final copy that was scored; deflated Sharpe 0.74 and 0.21. A dictionary reading of the same calls finds the same effect; forty alternative designs chosen on earlier data do not improve the test period; a language-model reading of the calls (22% done) adds nothing so far. Not yet run: an LLM reading of the calls, the preliminary-transcript clock, quotes |

Results of studies 1 and 2: [`results/RESULTS.md`](results/RESULTS.md) (one run, 9,612
events, test period 2024-04 to 2026-08). Results of study 3: the report below (its tables are rebuilt by `report/build_report.py`).

**Report:** [`report/report.pdf`](report/report.pdf) and the same report as one self-contained web page,
[`report/report.html`](report/report.html) (download and open; GitHub shows the source of an HTML file, not the page).
Chinese version: [`report/report_zh.pdf`](report/report_zh.pdf), [`report/report_zh.html`](report/report_zh.html).

| To rebuild | Command | Needs |
|---|---|---|
| Tables, figures, `numbers.json` | `python report/build_report.py <handoff folder>` (add `--lang zh` for the Chinese labels) | the research panel (licensed data, not in git); `pip install -e ".[report]"` |
| `report.pdf` | `cd report && latexmk -pdf report.tex` | LaTeX |
| `report_zh.pdf` | `cd report && latexmk -xelatex report_zh.tex` | XeLaTeX and the font Noto Serif CJK SC |
| `report.html`, `report_zh.html` | `python report/build_html.py report/report.tex` (or `report_zh.tex`) | pandoc 3, poppler (`pdftocairo`), LaTeX |

**Measured trading costs.** The call study charges each position the quoted half-spread at entry and exit.
`scripts/build_quote_requests.py <handoff folder>` lists the (symbol, time) pairs that need a quote;
`scripts/pull_alpaca_quotes.py` asks Alpaca (free plan, keys from the environment) for the first quote at or after each
time. `report/build_report.py` reads the quotes from `<handoff folder>/data/alpaca_quotes.csv` or, if that is missing,
from the copy in `results/data/alpaca_quotes.csv`; the request list used is `results/data/quote_requests.csv`.

**Which code produces which result.** Every number in the report is written by one function of
`report/build_report.py` into `report/numbers.json`, `report/tables/` and `report/figures/`.

| Report section | Function in `build_report.py` | Inputs beyond the research panel |
|---|---|---|
| 5.1 when the call is priced, including the robustness table | `first_writeup` | Sanket's result tables in the handoff folder |
| 5.1.4 the trading signal under the four association tests | `other_tests` | none |
| 5.2 return from trading on the change in call tone (entry clocks, years, costs) | `add_costs`, `portfolio` | `data/alpaca_quotes.csv` in the handoff folder: Alpaca SIP quotes at entry and exit of each position (pulled with `pull_alpaca_quotes.py`; not in git) |
| numbers in the text that depend on measured costs | `cost_macros`, `model_macros` → `tables/costnums.tex` | none |
| 5.2.1 the portfolio as a trader would book it (per position, calendar time, drawdown, common sample) | `trading_metrics` | `results/data/` press-release reader scores, for the common sample |
| 5.2.2 exact split of the return; 5.4 where the return comes from | `explain` | none |
| 5.3.1 second reader: the dictionary | `call_readers` | `dictionary_call_counts.parquet` (`newsalpha call-dictionary`) |
| 5.3.2 fitted weights (ridge, gradient-boosted trees, embedding probe) | `ml_models` | same as 5.3.3 |
| 5.3.3 forty alternative designs | `design_search` | dictionary counts; `call_uncertainty.parquet` (`report/build_call_uncertainty.py`); `finbert_call_embeddings.parquet` (Sanket) |
| 4 press-release study (4.1 to 4.5) | `release_study`, `readers` | the run folder under `results/runs/` (`newsalpha ablate`); `results/data/` reader scores (`newsalpha read-llm`, `newsalpha prep-text`) |

`qwen_calls` (the language model on the calls, `notebooks/qwen_calls_colab.ipynb`) gives Section 5.3.2, which covers
the 121 firms read before the run stopped. `underreaction` (strong news, weak reaction) still runs and writes to
`numbers.json` but is not in the report: it found no support for its hypothesis.

The derived input files hold licensed text or data and are kept in the handoff folder's `data/`, not in git. A part
whose inputs are missing is skipped with a message. `report/embedding_ladder.py <handoff folder>` is a robustness
check that is not in the report: the embedding probe of Section 5.3.2 with 2 to 160 principal components per block.
`notebooks/second_classifier_colab.ipynb` scores the calls with a second sentence classifier (ProsusAI/finbert); it
has not been run.

**Readers of the text.** A reader turns a text into a number; it does not trade. Each one is compared on the same
text and the same events before its score goes into a trading rule.

| Reader | Press releases | Earnings calls |
|---|---|---|
| Loughran-McDonald dictionary (baseline, no model) | run: `newsalpha prep-text` | run: `newsalpha call-dictionary --turns <root>/interim/turns_clean --out <handoff>/data/dictionary_call_counts.parquet` |
| FinBERT sentence tone | run (Sanket's scripts) | run (Sanket's scripts) |
| Local LLM, P(Yes) to six questions | run: `newsalpha read-llm --config configs/wrds_earnings.yaml` | **partly run** on a Colab GPU (1,476 calls of 121 firms); local command: `newsalpha read-llm --config configs/wrds_earnings.yaml --calls <root>/interim/turns_clean --years 2023 2024 2025 2026` |

Without the local server, the same reading runs on a Colab GPU: `notebooks/qwen_calls_colab.ipynb` (its input file is built by
`notebooks/build_qwen_inputs.py` and holds licensed text, so it is not in git). The notebook states, before any call is read, how its result will be used.

The call run reads the prepared remarks (12,000 characters by default), asks the same six questions worded for a
call, and writes `interim/text_llm_<model>_probes_v1_calls.parquet` keyed by transcript id. It needs the local model
server of study 2 and takes the years from mid-2023 so that every call in the test period has a previous call.

The numbers are computed once, in `build_report.py`; the two languages and the two formats share them. When the
English text changes, change `report_zh.tex` in the same commit.

**Open items**

0. Rerun the ladder (`newsalpha ablate --config configs/wrds_earnings.yaml`): it now reports
   how much of each strategy's profit is the post-release drift and how much the model
   chose. Then the three follow-ups listed at the end of `results/RESULTS.md`.
1. Run `newsalpha clock-card --root <data>` on the full call data (anyone with the Drive folder).
2. IBES surprise is missing for every 2026 call, the year that matters most. Needs a re-pull.
3. The call data has trades but no quotes. Decide: TAQ pull for call windows, or a spread model.

## The design in one table

Each row adds one block of features to the row above, on the same events, folds and trading
rule. Columns are the hypotheses.

| Rung | H1 The text holds information beyond the numbers | H2 The market has not priced it yet | H3 It survives costs |
|---|---|---|---|
| B0 prices only | baseline | return left at each entry delay | net of spread, impact, borrow |
| B1 + surprise (SUE) | what the numbers alone explain | post-announcement drift | same |
| B2 + FinBERT tone | out-of-sample gain over B1 | how fast tone is absorbed | trade only if forecast > cost |
| B3 + LLM fields | gain over B2 | entry at the news versus at the open | same, plus model cost |
| B4 + agreement filter | are forecasts better when methods agree | | skip trades where methods disagree |

Rules that hold for every rung: walk-forward training with a purge gap; every choice made on
validation; the test period scored once; Sharpe ratios deflated by the number of trials;
LLM results reported only after the model's cutoff (`eval.test_start`).

Before a text score is modelled it passes two checks, clock and reliability:
[docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md).

## Quickstart (no keys, no data)

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"            # add ",ml" for FinBERT, embeddings, LoRA; ",wrds" for study 1
pytest                                        # includes the no-look-ahead tests
newsalpha run --config configs/synthetic.yaml # full pipeline on a simulated market
cat data/runs/synthetic_demo_*/report.md
```

The synthetic world plants a known underreaction, so its numbers are large by construction.
They show the pipeline works, not that the strategy does.

## Commands

| Command | What it does | Study |
|---|---|---|
| `newsalpha run --config C` | the seven stages for one config | any |
| `newsalpha prep-events --config C` | build the earnings event table from WRDS | 1 |
| `newsalpha pull-taq --config C` | pull TAQ quotes and trades around each event (hours, resumable) | 1 |
| `newsalpha ablate --config C` | the benchmark ladder: every block in `model.blocks` on identical folds | 1, 2 |
| `newsalpha prep-text --config C` | press-release text from EDGAR + dictionary features | 2 |
| `newsalpha read-llm --config C` | a local LLM reads every release (resumable, refuses a model released after `test_start`) | 2 |
| `newsalpha compare --configs C1 C2` | several ladders; winner chosen on validation | 2 |
| `newsalpha clock-card --root DATA` | call returns from three clocks; where a score's association sits | 3 |
| `newsalpha reliability --extractions a=F1 b=F2` | agreement between extraction methods, field by field | 2, 3 |
| `newsalpha extract --config C` | stages 1-4 only (warms the extraction cache) | any |

## How the pipeline works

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

### Stages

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

## Study 1: S&P 500 earnings releases (WRDS)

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

## Study 2: does reading the press release add anything?

Why this design, from recent work:

| Finding | Source | What the pipeline does about it |
|---|---|---|
| Earnings numbers are priced within minutes; the language (calls, commentary) is priced by the next session | [Fast Numbers, Slow Language](https://arxiv.org/abs/2606.29734) | `align.entry_anchor: open` enters at the regular open; the ladder is run at the news and at the open |
| After-hours, spreads eat the post-release move for liquid names since 2016 | [Warp speed price moves](https://arxiv.org/abs/2601.08962) | Entry at the open avoids the widest spreads; fills stay at bid/ask |
| Press-release text is about as informative as the surprise for the announcement return, but priced by the open | [Extracting the Structure of Press Releases](https://arxiv.org/abs/2509.24254) | The text rung must beat B1 **after costs**, not just correlate with returns |
| Masking company names loses more information than look-ahead bias adds | [Anonymization and Information Loss](https://arxiv.org/abs/2511.15364) | No masking; the guard is a test window after the model's cutoff |

```bash
export SEC_USER_AGENT="Your Name your@email"
newsalpha prep-text --config configs/wrds_earnings.yaml     # press releases + dictionary (B2)
sh scripts/serve_llm.sh &                                   # local model behind an OpenAI-style endpoint
newsalpha read-llm  --config configs/wrds_earnings.yaml     # six Yes/No probabilities per release (B3)
newsalpha ablate    --config configs/wrds_earnings.yaml     # the ladder B_drift ... B3_llm
```

Design variants, each the same ladder with one change. `compare` runs the ladders, counts
the trials of all designs together for every deflated Sharpe, and picks the winner by
**validation** net Sharpe; choosing by the test columns would be selection on the test set.

```bash
newsalpha compare --configs configs/wrds_earnings.yaml configs/wrds_earnings_filing.yaml  # text readable only once on EDGAR
newsalpha compare --configs configs/wrds_earnings.yaml configs/wrds_earnings_open.yaml    # enter at the regular open
newsalpha ablate  --config  configs/wrds_earnings_tone.yaml                               # exploratory: tone only
```

- **Text** (`data/prep/press_release_part1.py`): Exhibit 99.1 of each matched 8-K ->
  `interim/press_releases.parquet`. The reader sees the narrative only (`extraction/earnings_text.py`).
- **Point-in-time text** (`data.text_clock`): `release` = readable at the release minute
  (newswire feed); `filing` = only once the 8-K is on EDGAR. Rows entered earlier get no
  text feature of any kind (`text_ready = 0`).
- **Reading the result**: `ablation.md` gives each rung against the one below it, and under
  *Is it the model or the drift?* how much of the profit shorting or buying every release
  would have earned anyway.

## Study 3: earnings calls (pre-checks only so far)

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

## Data layout

`data.root` points at a local copy of the Drive `230P/data` folder. Nothing under it is ever
committed.

```
raw/calls.parquet, call_symbols.parquet     earnings calls and their symbols        (study 3)
raw/intraday_1m/day0=YYYY-MM-DD.parquet     minute trades around each call          (study 3)
raw/transcripts/year=YYYY/part-*.parquet    call text, one row per spoken part      (study 3)
processed/finbert_call_tone.parquet         FinBERT tone per call                   (study 3)
raw/ibes_surprise.parquet                   earnings surprise                       (studies 1, 3)
raw/daily_returns.parquet                   daily returns                           (studies 1, 3)
interim/earnings_events.parquet             written by prep-events                  (study 1)
raw/taq/                                    written by pull-taq                     (study 1)
interim/press_releases.parquet              written by prep-text (143 MB, Drive)    (study 2)
interim/text_*.parquet                      dictionary and LLM features per event   (study 2)
runs/                                       every run's report, keyed by config hash
```

## Repository layout

```
configs/                 one YAML = one fully specified run
src/newsalpha/
  pipeline.py            the seven stages in order: read this first
  cli.py                 the commands above
  config.py, schemas.py  typed config; the tables passed between stages
  calendar.py, align.py  NYSE sessions, event minute, point-in-time quotes
  data/sources/          wrds_earnings.py (studies 1-2), calls.py (study 3), synthetic.py, alpaca.py
  data/prep/             earnings.py, taq.py, press_release_part1.py: build the real-data tables
  extraction/            rules, dictionary, FinBERT, LLM, probe; earnings_text.py (press
                         releases: dictionary + local LLM); prompts/
  signals/               novelty against prior news; disagreement between methods
  features/              panel.py (event x delay x horizon), gap.py (reaction gap)
  models/                walkforward.py, base.py (Ridge, LightGBM), calibrate.py
  trading/               costs, trade rule, sizing, backtest with bid/ask fills
  evaluation/            ablation (ladder), attribution (drift vs model), compare, clocks,
                         reliability, metrics, report
  distill/               teacher labels -> LoRA student (optional)
results/                 RESULTS.md, the run's reports and the small text-feature tables
report/                  report.tex, report.pdf, build_report.py (tables, figures, numbers.json)
tests/                   look-ahead, calendar, extraction, trading, end-to-end
docs/ARCHITECTURE.md     data contracts, timing rules, extension points
docs/EXPLAINABILITY.md   the checks and attributions planned for every result
docs/OPTIONS.md          optional pieces: novelty, disagreement, distillation, calibrated filter
```

## Security

Keep this repository **private** while the GPU server is registered as a
self-hosted runner: on a public repo, a fork's pull request can run code on it.
GPU workflows are manual (`workflow_dispatch`) and only run once a runner with
labels `self-hosted, gpu` is registered.

No data, API keys or WRDS credentials go into the repository. Keys live in `~/.newsalpha.env`
on the machine that runs the job (`.env.example` lists the names).
