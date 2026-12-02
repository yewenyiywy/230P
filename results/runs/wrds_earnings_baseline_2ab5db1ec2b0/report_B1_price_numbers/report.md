# wrds_earnings_baseline (2ab5db1ec2b0)

Selected on validation among delays >= 2 min: entry delay 60 min, horizon close_t0, variant short_only_hedged (decay and capacity use it). Trials counted for the deflated Sharpe: 120.

## Headline (test, after costs)

| variant | net_pnl | net_sharpe | deflated_sharpe | max_drawdown | net_bps_per_trade | est_cost_bps_per_trade | n_trades | hit_rate | payoff_ratio |
|---|---|---|---|---|---|---|---|---|---|
| long_short_hedged | 69,975.762 | 0.871 | 0.103 | -0.038 | 13.574 | 19.378 | 1391 | 0.506 | 1.046 |
| short_only_hedged | 113,766.429 | 1.564 | 0.425 | -0.031 | 27.456 | 19.227 | 1134 | 0.522 | 1.056 |
| long_only_hedged | -43,790.667 | -1.114 | 0.000 | -0.064 | -47.677 | 20.044 | 257 | 0.436 | 1.026 |
| long_only | -45,327.390 | -1.103 | 0.000 | -0.067 | -35.288 | 19.063 | 263 | 0.464 | 0.976 |

## Decay curve (test)

| delay_min | net_bps_per_trade | net_sharpe | n_trades | rank IC |
|---|---|---|---|---|
| 2 | 13.070 | 0.877 | 721 | -0.036 |
| 5 | 9.024 | 0.586 | 838 | 0.032 |
| 10 | 3.211 | 0.902 | 957 | -0.013 |
| 15 | 19.611 | 0.976 | 1031 | -0.016 |
| 30 | 25.459 | 1.626 | 1093 | 0.044 |
| 60 | 27.456 | 1.564 | 1134 | 0.026 |

## Capacity (test): same strategy at larger capital

| capital | net P&L | net bps/trade | net Sharpe |
|---|---|---|---|
| 1,000,000 | 113,766 | 27.456 | 1.564 |
| 10,000,000 | 983,519 | 32.598 | 1.410 |
| 100,000,000 | 7,240,818 | 27.171 | 1.334 |
