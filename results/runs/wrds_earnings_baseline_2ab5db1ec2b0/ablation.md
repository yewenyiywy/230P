# Benchmark ladder: wrds_earnings_baseline

Test period starts 2024-04-01. Pre-registered strategy: entry 2 min after the news, exit close_t0. Trials counted for the deflated Sharpe: 300.

Returns per trade: *at bid/ask* fills buys at the ask and sells at the bid (spreads paid) and adds the hedge; *net* also subtracts impact, borrow and the hedge's costs; *est. cost* is the ex-ante cost the trade rule compared the forecast with. Net Sharpe is annualised; (t) = Sharpe x sqrt(years). Shorts are skipped while the Rule 201 short-sale circuit breaker is on (`trading.rule201`).

## Pre-registered strategy (test, after costs)

| block | variant | val IC | test IC (NW t) | net Sharpe (t) | deflated SR | net bps/trade | at bid/ask bps/trade | est. cost bps | trades | hit rate |
|---|---|---|---|---|---|---|---|---|---|---|
| B_drift | long_short_hedged | -0.0137 | 0.0133 (0.44) | 1.24 (1.92) | 0.17 | 13.1 | 15.0 | 23.0 | 1132 | 0.508 |
| B_drift | short_only_hedged | -0.0137 | 0.0133 (0.44) | 1.24 (1.92) | 0.17 | 13.1 | 15.0 | 23.0 | 1132 | 0.508 |
| B0_price | long_short_hedged | 0.0090 | -0.0160 (-0.39) | 0.26 (0.40) | 0.01 | -3.4 | -1.3 | 23.8 | 948 | 0.514 |
| B0_price | short_only_hedged | 0.0090 | -0.0160 (-0.39) | 0.73 (1.13) | 0.04 | 25.8 | 28.0 | 24.2 | 798 | 0.534 |
| B1_price_numbers | long_short_hedged | 0.0041 | -0.0358 (-1.00) | 0.23 (0.36) | 0.01 | -9.4 | -7.3 | 23.4 | 886 | 0.500 |
| B1_price_numbers | short_only_hedged | 0.0041 | -0.0358 (-1.00) | 0.88 (1.35) | 0.06 | 13.1 | 15.2 | 23.3 | 721 | 0.519 |
| B2_text_dictionary | long_short_hedged | 0.0322 | -0.0571 (-1.67) | -0.12 (-0.19) | 0.00 | -25.0 | -22.9 | 23.0 | 894 | 0.488 |
| B2_text_dictionary | short_only_hedged | 0.0322 | -0.0571 (-1.67) | 0.36 (0.55) | 0.01 | -1.2 | 1.0 | 23.2 | 709 | 0.505 |
| B3_llm | long_short_hedged | 0.0211 | -0.0261 (-0.63) | 0.64 (0.99) | 0.03 | -18.9 | -16.9 | 23.9 | 889 | 0.497 |
| B3_llm | short_only_hedged | 0.0211 | -0.0261 (-0.63) | 1.09 (1.69) | 0.11 | 4.0 | 6.1 | 23.9 | 708 | 0.518 |

## Increment over the previous rung (test)

| block | vs | Δ IC (NW t) | spanning alpha, ann. (NW t) | R² |
|---|---|---|---|---|
| B0_price | B_drift | -0.0410 (-0.76) | -0.0016 (-0.08) | 0.070 |
| B1_price_numbers | B0_price | -0.0198 (-0.52) | 0.0027 (0.26) | 0.551 |
| B2_text_dictionary | B1_price_numbers | -0.0213 (-0.68) | -0.0079 (-0.64) | 0.524 |
| B3_llm | B2_text_dictionary | 0.0309 (0.93) | 0.0225 (1.75) | 0.553 |

## Strategy chosen on validation, scored on test

| block | chosen | val net Sharpe | test net Sharpe (t) | deflated SR | net bps/trade | trades |
|---|---|---|---|---|---|---|
| B_drift | d=30 t3 long_short_hedged | 0.91 | 0.23 (0.35) | 0.01 | 6.8 | 1798 |
| B0_price | d=60 close_t0 short_only_hedged | 1.69 | 1.32 (2.03) | 0.19 | 18.5 | 1235 |
| B1_price_numbers | d=60 close_t0 short_only_hedged | 1.46 | 1.56 (2.41) | 0.31 | 27.5 | 1134 |
| B2_text_dictionary | d=60 close_t0 short_only_hedged | 1.50 | 1.27 (1.96) | 0.17 | 27.3 | 1143 |
| B3_llm | d=60 close_t0 short_only_hedged | 1.43 | 1.37 (2.12) | 0.21 | 12.7 | 1125 |

## Decay over entry delay (test, exit close_t0)

| block | variant | delay (min) | IC | at bid/ask bps | net bps | net Sharpe (t) | trades |
|---|---|---|---|---|---|---|---|
| B_drift | long_short_hedged | 2 | 0.0133 | 15.0 | 13.1 | 1.24 (1.92) | 1132 |
| B_drift | long_short_hedged | 5 | 0.0065 | 6.9 | 4.9 | 0.83 (1.27) | 1310 |
| B_drift | long_short_hedged | 10 | -0.0011 | 14.6 | 12.6 | 0.36 (0.56) | 1221 |
| B_drift | long_short_hedged | 15 | 0.0066 | 12.7 | 10.7 | 0.68 (1.05) | 1388 |
| B_drift | long_short_hedged | 30 | -0.0564 | 32.2 | 30.2 | 0.39 (0.61) | 1268 |
| B_drift | long_short_hedged | 60 | -0.0352 | 11.8 | 9.8 | -0.26 (-0.40) | 1236 |
| B_drift | short_only_hedged | 2 | 0.0133 | 15.0 | 13.1 | 1.24 (1.92) | 1132 |
| B_drift | short_only_hedged | 5 | 0.0065 | 6.9 | 4.9 | 0.83 (1.27) | 1310 |
| B_drift | short_only_hedged | 10 | -0.0011 | 14.6 | 12.6 | 0.36 (0.56) | 1221 |
| B_drift | short_only_hedged | 15 | 0.0066 | 12.7 | 10.7 | 0.68 (1.05) | 1388 |
| B_drift | short_only_hedged | 30 | -0.0564 | 32.2 | 30.2 | 0.39 (0.61) | 1268 |
| B_drift | short_only_hedged | 60 | -0.0352 | 11.8 | 9.8 | -0.26 (-0.40) | 1236 |
| B0_price | long_short_hedged | 2 | -0.0160 | -1.3 | -3.4 | 0.26 (0.40) | 948 |
| B0_price | long_short_hedged | 5 | 0.0570 | 17.5 | 15.2 | 0.50 (0.77) | 1118 |
| B0_price | long_short_hedged | 10 | 0.0370 | 6.8 | 4.5 | 0.14 (0.21) | 1213 |
| B0_price | long_short_hedged | 15 | 0.0328 | 13.5 | 11.1 | 0.49 (0.76) | 1302 |
| B0_price | long_short_hedged | 30 | 0.0394 | 5.4 | 3.0 | 1.00 (1.54) | 1383 |
| B0_price | long_short_hedged | 60 | -0.0037 | 11.0 | 8.6 | 0.74 (1.13) | 1460 |
| B0_price | short_only_hedged | 2 | -0.0160 | 28.0 | 25.8 | 0.73 (1.13) | 798 |
| B0_price | short_only_hedged | 5 | 0.0570 | 22.4 | 20.0 | 0.84 (1.29) | 966 |
| B0_price | short_only_hedged | 10 | 0.0370 | 20.5 | 18.1 | 0.79 (1.22) | 1027 |
| B0_price | short_only_hedged | 15 | 0.0328 | 28.1 | 25.7 | 0.92 (1.42) | 1104 |
| B0_price | short_only_hedged | 30 | 0.0394 | 18.1 | 15.6 | 1.31 (2.02) | 1147 |
| B0_price | short_only_hedged | 60 | -0.0037 | 21.0 | 18.5 | 1.32 (2.03) | 1235 |
| B1_price_numbers | long_short_hedged | 2 | -0.0358 | -7.3 | -9.4 | 0.23 (0.36) | 886 |
| B1_price_numbers | long_short_hedged | 5 | 0.0318 | -0.3 | -2.6 | 0.17 (0.26) | 1008 |
| B1_price_numbers | long_short_hedged | 10 | -0.0134 | -13.3 | -15.7 | 0.32 (0.48) | 1158 |
| B1_price_numbers | long_short_hedged | 15 | -0.0163 | 6.6 | 4.2 | 0.58 (0.90) | 1253 |
| B1_price_numbers | long_short_hedged | 30 | 0.0437 | 11.3 | 8.9 | 0.91 (1.40) | 1329 |
| B1_price_numbers | long_short_hedged | 60 | 0.0261 | 16.0 | 13.6 | 0.87 (1.34) | 1391 |
| B1_price_numbers | short_only_hedged | 2 | -0.0358 | 15.2 | 13.1 | 0.88 (1.35) | 721 |
| B1_price_numbers | short_only_hedged | 5 | 0.0318 | 11.4 | 9.0 | 0.59 (0.90) | 838 |
| B1_price_numbers | short_only_hedged | 10 | -0.0134 | 5.6 | 3.2 | 0.90 (1.39) | 957 |
| B1_price_numbers | short_only_hedged | 15 | -0.0163 | 22.1 | 19.6 | 0.98 (1.51) | 1031 |
| B1_price_numbers | short_only_hedged | 30 | 0.0437 | 27.9 | 25.5 | 1.63 (2.51) | 1093 |
| B1_price_numbers | short_only_hedged | 60 | 0.0261 | 29.9 | 27.5 | 1.56 (2.41) | 1134 |
| B2_text_dictionary | long_short_hedged | 2 | -0.0571 | -22.9 | -25.0 | -0.12 (-0.19) | 894 |
| B2_text_dictionary | long_short_hedged | 5 | 0.0314 | -10.0 | -12.3 | 0.22 (0.34) | 1067 |
| B2_text_dictionary | long_short_hedged | 10 | 0.0165 | -7.5 | -9.9 | -0.03 (-0.04) | 1168 |
| B2_text_dictionary | long_short_hedged | 15 | 0.0292 | 14.0 | 11.6 | 0.36 (0.55) | 1241 |
| B2_text_dictionary | long_short_hedged | 30 | 0.0168 | 8.8 | 6.4 | 0.86 (1.33) | 1346 |
| B2_text_dictionary | long_short_hedged | 60 | 0.0343 | 12.8 | 10.4 | 0.79 (1.21) | 1386 |
| B2_text_dictionary | short_only_hedged | 2 | -0.0571 | 1.0 | -1.2 | 0.36 (0.55) | 709 |
| B2_text_dictionary | short_only_hedged | 5 | 0.0314 | -3.3 | -5.7 | 0.56 (0.86) | 868 |
| B2_text_dictionary | short_only_hedged | 10 | 0.0165 | 5.6 | 3.2 | 0.37 (0.57) | 955 |
| B2_text_dictionary | short_only_hedged | 15 | 0.0292 | 25.0 | 22.6 | 0.64 (0.99) | 1018 |
| B2_text_dictionary | short_only_hedged | 30 | 0.0168 | 21.6 | 19.1 | 1.14 (1.76) | 1107 |
| B2_text_dictionary | short_only_hedged | 60 | 0.0343 | 29.8 | 27.3 | 1.27 (1.96) | 1143 |
| B3_llm | long_short_hedged | 2 | -0.0261 | -16.9 | -18.9 | 0.64 (0.99) | 889 |
| B3_llm | long_short_hedged | 5 | 0.0245 | -7.9 | -10.1 | 0.73 (1.12) | 1045 |
| B3_llm | long_short_hedged | 10 | 0.0022 | -20.1 | -22.4 | 0.23 (0.36) | 1155 |
| B3_llm | long_short_hedged | 15 | -0.0063 | -0.7 | -3.0 | 0.27 (0.42) | 1243 |
| B3_llm | long_short_hedged | 30 | 0.0086 | -7.3 | -9.7 | 0.90 (1.39) | 1355 |
| B3_llm | long_short_hedged | 60 | -0.0027 | -4.6 | -7.0 | 0.71 (1.10) | 1392 |
| B3_llm | short_only_hedged | 2 | -0.0261 | 6.1 | 4.0 | 1.09 (1.69) | 708 |
| B3_llm | short_only_hedged | 5 | 0.0245 | 3.9 | 1.6 | 0.95 (1.47) | 831 |
| B3_llm | short_only_hedged | 10 | 0.0022 | -6.5 | -8.9 | 0.67 (1.02) | 916 |
| B3_llm | short_only_hedged | 15 | -0.0063 | 18.8 | 16.3 | 0.56 (0.86) | 996 |
| B3_llm | short_only_hedged | 30 | 0.0086 | 6.6 | 4.2 | 1.20 (1.85) | 1102 |
| B3_llm | short_only_hedged | 60 | -0.0027 | 15.2 | 12.7 | 1.37 (2.12) | 1125 |
