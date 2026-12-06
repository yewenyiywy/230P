# wrds_earnings_baseline (2ab5db1ec2b0)

Selected on validation among delays >= 2 min: entry delay 60 min, horizon close_t0, variant short_only_hedged (decay and capacity use it). Trials counted for the deflated Sharpe: 120.

## Headline (test, after costs)

| variant | net_pnl | net_sharpe | deflated_sharpe | max_drawdown | net_bps_per_trade | est_cost_bps_per_trade | n_trades | hit_rate | payoff_ratio |
|---|---|---|---|---|---|---|---|---|---|
| long_short_hedged | 59,260.014 | 0.712 | 0.066 | -0.053 | -7.043 | 19.467 | 1392 | 0.494 | 0.990 |
| short_only_hedged | 102,237.048 | 1.374 | 0.310 | -0.032 | 12.710 | 19.391 | 1125 | 0.512 | 1.019 |
| long_only_hedged | -42,977.033 | -1.060 | 0.000 | -0.072 | -90.273 | 19.787 | 267 | 0.416 | 0.915 |
| long_only | -45,899.055 | -1.084 | 0.000 | -0.076 | -87.221 | 18.912 | 270 | 0.419 | 0.930 |

## Decay curve (test)

| delay_min | net_bps_per_trade | net_sharpe | n_trades | rank IC |
|---|---|---|---|---|
| 2 | 3.967 | 1.093 | 708 | -0.026 |
| 5 | 1.612 | 0.952 | 831 | 0.024 |
| 10 | -8.911 | 0.667 | 916 | 0.002 |
| 15 | 16.307 | 0.557 | 996 | -0.006 |
| 30 | 4.156 | 1.198 | 1102 | 0.009 |
| 60 | 12.710 | 1.374 | 1125 | -0.003 |

## Capacity (test): same strategy at larger capital

| capital | net P&L | net bps/trade | net Sharpe |
|---|---|---|---|
| 1,000,000 | 102,237 | 12.710 | 1.374 |
| 10,000,000 | 981,529 | 11.259 | 1.447 |
| 100,000,000 | 8,843,569 | 11.488 | 1.698 |
