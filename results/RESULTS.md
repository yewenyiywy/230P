# Does an LLM reading of the earnings press release add tradable value?

*Benchmark ladder on S&P 500 earnings releases, entered in extended hours. Run of 2026-12-01: `wrds_earnings_baseline_2ab5db1ec2b0`, branch `feat/llm-text-rung`.*

## Bottom line

**Not with this reader, and no rung shows skill at picking stocks.** Adding the reading of a small local LLM (Qwen1.5-7B, 4-bit, about a fifth of each release) does not beat the rungs without it, and nothing survives the deflated Sharpe. The short-only profits that appear in every rung are, per trade, about what shorting every release would have earned (next section).
- **Pre-registered strategy** (entry 2 min after the release): no rung reaches t = 2. B3 is no better than the no-information drift rung, and is not significantly better than any rung below it except the B2 dictionary rung, which loses money (short-only only).
- **Strategy chosen on validation:** four of five rungs pick the same one: short-only, entry 60 min after the release, exit at t0's close.
  - B0, B1 and B3 reach about t = 2 on test (B2 1.96).
  - B_drift's Sharpe at d = 60 is negative while B0's is positive, but per trade B_drift also earns there (+9.8 bp). Whether the price features add anything beyond the drift is not settled by this run; the LLM adds nothing over B1.
  - Deflated Sharpe is 0.19 to 0.31 against 300 trials, so it is not significant after the search.
- **The LLM reads the releases sensibly:**
  - Its "beat" probability has a rank correlation of 0.35 with SUE.
  - Its "raised guidance" probability has 0.49 with the dictionary flag.
  - What it reads does not predict the return from entry to exit. By the time an automated reader could trade, the content is in the price.

## What the profit is made of

Read from the decay table of `ablation.md` (test, exit `close_t0`, return per trade at bid/ask, equal-weighted):

| Entry delay (min) | B_drift, shorts | B0 shorts | B1 shorts | B2 shorts | B3 shorts | Longs, B0 to B3 (implied) |
|---|---|---|---|---|---|---|
| 2 | +15.0 | +28.0 | +15.2 | +1.0 | +6.1 | -157 to -106 |
| 5 | +6.9 | +22.4 | +11.4 | -3.3 | +3.9 | -58 to -13 |
| 10 | +14.6 | +20.5 | +5.6 | +5.6 | -6.5 | -103 to -67 |
| 15 | +12.7 | +28.1 | +22.1 | +25.0 | +18.8 | -79 to -37 |
| 30 | +32.2 | +18.1 | +27.9 | +21.6 | +6.6 | -68 to -51 |
| 60 | +11.8 | +21.0 | +29.9 | +29.8 | +15.2 | -88 to -44 |
| **Mean** | **+15.5** | **+23.0** | **+18.7** | **+13.3** | **+7.4** | |
| **Mean minus B_drift** | | +7.5 | +3.2 | -2.2 | -8.2 | |

- **Shorts.** B_drift knows nothing about the event and shorts whenever the average drift beats the cost. Its shorts earn +15.5 bp. The shorts chosen by B0 to B3 earn between 8 bp less and 8 bp more. That is the size of the noise between delays, so the models' short picks are not distinguishable from shorting everything.
- **Longs.** The long-short variant takes the same shorts plus the longs, so the longs' return follows from the two rows of the table (long-short total minus short-only total, divided by the extra trades: 150 to 267 longs per cell). In all 24 cells the longs lose, by 13 to 157 bp per trade. A long that paid the spread into a market drifting down by the amount the shorts earn would lose about that much, so the long picks show no skill either.
- **So.** Short-only beats long-short because the sample drifted down after releases, not because the models short well. The Sharpe differences between rungs come from position sizes (B3 long-short loses 19 bp per trade equal-weighted and still has a positive Sharpe), not from better choices.
- **Not yet known.** These are equal-weighted means read off a summary table. Whether the drift itself is real (and tradable going forward) or a feature of fills in thin extended-hours markets, and whether it is a reversal of the first move, needs the per-trade data. `newsalpha ablate` now writes this directly: *Is it the model or the drift?* (drift, picked, selection with a t-statistic, sizing, per side) and *Raw drift after entry* (mid to mid, by delay, by year, after up-moves and down-moves). All rungs lose in 2026, which the by-year columns will show for the drift itself.

## Setup

| Item | Choice |
|---|---|
| Events | S&P 500 earnings, 2018-01 to 2026-08. The release minute is calibrated from the trade-count burst. |
| Entry | Extended hours, `d` minutes after the minute following the release minute, at the bid or ask. |
| Exit | `close_t0`: the close of the session the release belongs to. That is the same day for pre-market releases and the next day for after-hours ones. |
| Return | Hedged with SPY. Costs are the spread paid, square-root impact, borrow and the hedge. |
| Model | LightGBM, walk-forward, retrained every 3 months. The first test fold is 2020-01. |
| Validation | 2020-01 to 2024-03. |
| Test | 2024-04 to 2026-08 (about 2.4 years). It starts after the LLM's weights were frozen. |
| Rule 201 | Shorts are skipped while the SEC short-sale circuit breaker is on (see the last section). |

### The ladder

Same panel, folds, model and trading rule for every rung; only the features change.

| Rung | Adds |
|---|---|
| `B_drift` | Only session, horizon and delay: the average post-release drift. |
| `B0_price` | The market's reaction since the release, pre-news drift, spread, quote activity, size, momentum, volatility, B/M. |
| `B1_price_numbers` | The IBES surprise (SUE) and the reaction it "deserves" (a ridge-regression gap). |
| `B2_text_dictionary` | The press release read by a dictionary: Loughran-McDonald tone, and phrases for raised, lowered or reaffirmed guidance and "record". |
| `B3_llm` | The press release read by an LLM: P(Yes) to six questions (below), which also feed the reaction gap. |

### The LLM rung

- **Model.** `Qwen1.5-7B-Chat` (MLX 4-bit, `mlx-community/Qwen1.5-7B-Chat-4bit`, revision `efdba7c`, weights dated 2024-03-07). It runs locally.
  - The weights predate the test start, so the model cannot know test-period outcomes.
  - `newsalpha read-llm` refuses to run a model released on or after `eval.test_start`.
- **Text.** The 8-K Item 2.02 Exhibit 99.1 (`EX-99` or `EX-99.01` when that is how it is numbered) matched to each event.
  - The LLM reads the narrative only: number tables and boilerplate are dropped.
  - It reads the first 5,000 characters, plus up to 1,500 characters of outlook sentences from later in the release. That is about 21% of an average release.
- **Questions.** Each is answered by reading P(Yes) from the first token's logprobs:
  - Is this release good news for the stock over the next day?
  - Are the results better than investors likely expected?
  - Was guidance raised?
  - Was guidance lowered?
  - Did margins improve?
  - Is there a material negative surprise?
- **Why probabilities rather than a JSON rating.** Discrete ratings from a 7B model barely varied (about 93% "+1"), so we read probabilities instead.
- **Coverage.** The LLM read 8,633 of the panel's 9,612 events; 8,617 have probes and 16 had too little narrative text to read. Events without text get median values plus a `has_text` flag.

### How the B3 strategy trades

**The LLM does not decide trades.** It turns the press release into six probabilities. A LightGBM model forecasts the return from those probabilities together with 33 other features, and a fixed rule turns the forecast into a trade. The other rungs trade the same way with fewer features.

1. **Release.** The release minute is calibrated from the trade-count burst. The entry is `d` minutes after the minute that follows it (2 min in the pre-registered strategy).
2. **Features, known at entry: 39 in all.**

   | Group | Features | Count |
   |---|---|---|
   | Price and firm | the reaction since the news `ar_react` (stock minus SPY, from the minute before the news to entry), pre-news run-up, spread, quote imbalance, volume surge, quote activity and age, momentum, volatility, size, B/M | 13 |
   | Timing | session, horizon, delay | 3 |
   | Numbers | four SUE measures, dispersion, number of estimates | 6 |
   | Reaction gap | `expected_react` and `gap` (step 3) | 2 |
   | Dictionary (B2) | `has_text`, tone, guidance phrases, "record" | 9 |
   | **LLM** | `llm_p_{good,beat,raise,lower,margin,negative}` | **6** |
3. **Reaction gap.** A ridge regression, fitted separately for each delay on the training fold only, predicts the reaction at entry from SUE and five LLM probabilities (all except `margin`). This gives `expected_react`, and `gap = expected_react - ar_react`. A positive gap means the market has so far moved less than the release "deserves".
4. **Forecast.** One pooled LightGBM regressor (300 trees, learning rate 0.03, 15 leaves) predicts the return from entry to exit minus SPY's. Delay and horizon are features, so one model covers every combination.
   - The model is walk-forward: it is retrained every 3 months, only on rows whose exit came at least 5 days before the fold starts.
5. **Trade rule.**
   - The side is the sign of the forecast; the short-only variant drops longs.
   - No short when the price is under $10 or while Rule 201 is on.
   - Estimated cost = entry half-spread + estimated exit half-spread + square-root impact + borrow (shorts) + the SPY hedge's spread.
   - Trade only if `side x forecast - estimated cost > 0`.
6. **Size.** `notional = $1M x 0.002 x edge / sigma_daily^2`, where edge = forecast minus estimated cost (step 5), capped at $50k (5% of capital), 1% of average daily volume, and, in extended hours, 5% of the dollar volume traded since the news. A larger edge or a calmer stock gets a larger position.
7. **Execution.** Buy at the ask, or sell short at the bid, with an equal and opposite SPY position. Exit at `close_t0` at the bid or ask.
8. **Which strategy is reported.**
   - **Pre-registered:** d = 2, exit `close_t0`.
   - **Chosen on validation:** the best net Sharpe over 6 delays x 5 horizons x 2 variants (long-short, short-only), scored once on test.

## Results

### Pre-registered strategy (test, d = 2, exit close_t0, after costs)

| Rung | Long-short Sharpe (t) | Short-only Sharpe (t) | Short-only net bp per trade | Short-only Sharpe without its 5 best days |
|---|---|---|---|---|
| B_drift* | 1.24 (1.92) | 1.24 (1.92) | +13.1 | 0.70 |
| B0_price | 0.26 (0.40) | 0.73 (1.13) | +25.8 | 0.09 |
| B1_price_numbers | 0.23 (0.36) | 0.88 (1.35) | +13.1 | 0.28 |
| B2_text_dictionary | -0.12 (-0.19) | 0.36 (0.55) | -1.2 | -0.22 |
| **B3_llm** | **0.64 (0.99)** | **1.09 (1.69)** | **+4.0** | **0.50** |

\* B_drift only ever shorts, so both columns are the same strategy.

- **Trial counts.** The deflated Sharpe (300 trials) is at most 0.17 for every rung.
- **Mean vs P&L.** "Net bp per trade" is an equal-weighted mean. B3's positive Sharpe with a small mean comes from sizing: notional-weighted, it makes +59 bp per trade short-only.
- **By year.** Every rung loses in 2026: B3 short-only is +3.04 in 2024, +1.53 in 2025 and -1.48 in 2026.

**B3 against each rung below it** (test, d = 2, short-only daily returns):

| B3 vs | Δ rank IC (NW t) | Spanning alpha per year (NW t), no factor controls |
|---|---|---|
| B_drift | -0.047 (-0.80) | +1.4% (0.92) |
| B0_price | -0.010 (-0.18) | +1.6% (1.14) |
| B1_price_numbers | +0.010 (0.23) | +1.3% (0.97) |
| B2_text_dictionary | +0.031 (0.93) | +2.2% (2.12) |

The only significant increment is over B2, which loses money. The ladder's own long-short increment over B2 has t = 1.75 with factor controls (`ablation.md`).

### Strategy chosen on validation, scored once on test

Four of five rungs choose the same strategy on validation: **short-only, d = 60 min, exit close_t0**. B_drift chooses d=30, t3, long-short.

| Rung | Validation Sharpe | Test Sharpe (t) | Deflated SR | Test Sharpe without its 5 best days | Test by year (2024 / 2025 / 2026) |
|---|---|---|---|---|---|
| B_drift (d=30, t3, long-short) | 0.91 | 0.23 (0.35) | 0.01 | — | — |
| B0_price | 1.69 | 1.32 (2.03) | 0.19 | 0.82 | 1.34 / 3.02 / -1.24 |
| B1_price_numbers | 1.46 | 1.56 (2.41) | 0.31 | 1.03 | 1.96 / 2.40 / -0.24 |
| B2_text_dictionary | 1.50 | 1.27 (1.96) | 0.17 | 0.69 | 1.75 / 2.02 / -0.27 |
| **B3_llm** | **1.43** | **1.37 (2.12)** | **0.21** | **0.82** | **2.40 / 1.76 / -0.45** |

- **What the edge is.** It is the most consistent result in the study: for B0 to B3, d = 60 short-only is positive in every validation year from 2020 to 2023, and on test in 2024 and 2025.
  - It comes from the price features: B_drift has no edge at d = 60 (test Sharpe -0.26), while B0 already has it.
  - The LLM does not improve on B1 at this strategy: spanning alpha +0.3% a year (t 0.30), Δ IC -0.029 (t -1.22).
- **Still not significant.** No deflated Sharpe comes close to 0.95, so this does not survive the number of strategies searched.

### What the LLM reads

Rank correlations across events:

| Probe | vs SUE | vs dictionary tone | vs dictionary "raised" flag | vs reaction at entry |
|---|---|---|---|---|
| good | 0.29 | 0.29 | 0.21 | 0.12 |
| beat | 0.35 | 0.27 | 0.21 | 0.16 |
| raise | 0.31 | 0.20 | **0.49** | 0.13 |
| lower | -0.24 | -0.18 | -0.09 | -0.11 |
| margin | 0.30 | 0.20 | 0.11 | 0.10 |
| negative | -0.25 | -0.34 | -0.14 | -0.09 |

The probes line up with the numbers, the dictionary and the market's first reaction. On their own, however, none has a significant daily rank IC with the return after entry (d = 2, close_t0) in either period.

| Signal | IC 2018-01 to 2024-03 (NW t) | IC on test (NW t) |
|---|---|---|
| good | +0.026 (1.00) | +0.006 (0.16) |
| beat | +0.010 (0.37) | -0.019 (-0.53) |
| raise | +0.002 (0.08) | -0.031 (-0.85) |
| lower | -0.025 (-0.99) | -0.020 (-0.64) |
| margin | -0.025 (-0.91) | +0.003 (0.08) |
| negative | -0.034 (-1.09) | -0.010 (-0.27) |
| LM tone (B2), for comparison | +0.014 (0.45) | +0.077 (2.76) |
| SUE, for comparison | +0.086 (3.26) | +0.045 (1.19) |

## Caveats

1. **Text clock.** This run assumes the press release can be read at the release minute, which needs a newswire feed (`data.text_clock: release`, now explicit in the config).
   - The 8-K usually reaches EDGAR a few minutes later. `configs/wrds_earnings_filing.yaml` is the same ladder with `text_clock: filing`: a row entered before the 8-K is on EDGAR sees no dictionary or LLM feature. The clock now applies to the event-level text features too (`lm_*`, `llm_*`, `g_*`, `w_*`).
   - The strategy chosen on validation enters 60 minutes after the release, when nearly every filing is in, so it should barely move; the 2-minute strategy will. Not yet run.
2. **Look-ahead before the test period.** The LLM's weights date from 2024-03, so it may know outcomes from the training and validation years. Only the test period is clean.
3. **Model.** The model is small (7B, 4-bit, early 2024) and reads only the narrative, about 21% of a release. A stronger model, or one that reads the tables, could do better. This result is about this reader.
   - One reader is also one measurement. Before a second LLM is added to the ladder, score the same releases with it and run `newsalpha reliability --extractions a=... b=...`: fields the two read differently are not ready to be features.
4. **Multiple testing.** We searched 300 combinations of rung, delay, horizon and variant, and several analyses here were run after the test period had been seen.
   - Read every t-statistic with the deflated Sharpe in mind.
   - The d = 60 short-only strategy was chosen on validation, as pre-specified.
5. **Rule 201 (fixed in this run).** The SEC circuit breaker is triggered only by regular-hours trades 10% below the prior close, and then binds for the rest of that day and the next.
   - An earlier version wrongly let extended-hours prices trigger it, which blocked 5–10% of test shorts. The fix was made because the earlier version was wrong, not because of its results.
   - It now flags 0.25% of test rows at d = 2.
   - The data have no daily low, so a session counts as triggered when its *close* is 10% down. Restrictions are therefore undercounted.
6. **Sizing.** P&L is notional-weighted (size grows with forecast edge over variance, capped at $50k, 1% of ADV, and 5% of the dollar volume since the news). Equal-weighted means per trade can differ in sign.

## Follow-ups this run points to

| Question | How | Status |
|---|---|---|
| Is the short profit the model or the drift? | rerun `newsalpha ablate --config configs/wrds_earnings.yaml`; read the two new sections | code merged, needs the rerun |
| Does the result depend on reading the release at the release minute? | `newsalpha compare --configs configs/wrds_earnings.yaml configs/wrds_earnings_filing.yaml` | config ready |
| Is entry at the regular open better than in extended hours? | `newsalpha compare --configs configs/wrds_earnings.yaml configs/wrds_earnings_open.yaml` | config ready |
| LM tone alone has a test IC of +0.077 (t 2.76), yet the nine-column B2 rung does worse than B1. Is one column enough? | `newsalpha ablate --config configs/wrds_earnings_tone.yaml` | exploratory: the idea came from a test-period table, so its test numbers are not clean; trials set to 360 |
| Why does Sharpe rise with capital while bp per trade falls? | the capacity table now shows mean position and the notional-weighted return next to the equal-weighted one | larger capital hits the liquidity caps, which moves weight from "largest forecast" to "most liquid"; the rerun shows the sizes |

## Files in this folder

| Path | What | Size |
|---|---|---|
| `runs/wrds_earnings_baseline_2ab5db1ec2b0/ablation.md`, `.json` | The ladder: every rung, variant, delay, increment | 40 KB |
| `runs/.../report_<rung>/report.md`, `.json` | Per rung: headline, decay, capacity, validation grid | 40 KB each |
| `data/text_llm_Qwen1.5-7B-Chat-4bit_probes_v1.parquet` | B3 features: `event_id` + `llm_p_{good,beat,raise,lower,margin,negative}` | 0.4 MB |
| `data/text_dictionary.parquet` | B2 features (`lm_*`, `g_*`, `w_record`, `log_words`) | 0.4 MB |
| Drive `interim/press_releases.parquet`, `interim/llm_cache/` (not in git: 143 MB) | The press-release texts the rungs read: `event_id, cik, accession, accepted_utc, doc_type, n_chars, text` | 138 MB |

**Licensing.** All of this is public SEC text or derived from it, plus model outputs, keyed by `event_id = <CRSP permno>_<IBES date>`.
- No WRDS prices, returns or estimates are included.
- The per-trade predictions (which contain TAQ quotes) stay on Drive, under `runs/`.

`event_id` joins to `interim/earnings_events.parquet` (on Drive).

**Texts are capped at 40,000 characters.** That cuts 29% of releases, mostly in the closing tables, and does not affect what the LLM read.

## Reproduce

```bash
# put the files where the pipeline expects them (data.root = data/230P)
cp results/data/text_dictionary.parquet results/data/text_llm_*.parquet data/230P/interim/
# the press-release texts and the reader's cache are on Drive (143 MB, not in git):
#   interim/press_releases.parquet, interim/llm_cache/Qwen1.5-7B-Chat-4bit_probes_v1.jsonl

# the ladder (needs the WRDS/TAQ prep from configs/wrds_earnings.yaml)
newsalpha ablate --config configs/wrds_earnings.yaml --rebuild-panel

# optional: rebuild the text yourself
newsalpha prep-text --config configs/wrds_earnings.yaml            # press releases + B2 (SEC_USER_AGENT)
sh scripts/serve_llm.sh &                                          # Apple silicon, .venv-mlx with mlx-lm
newsalpha read-llm --config configs/wrds_earnings.yaml --panel <panel.parquet>   # resumes from the cache
```

With the cache in place, `read-llm` finds every release already read and only rewrites the features. Reading from scratch takes about 8 s per release on an M4 (about 20 h for the panel).
