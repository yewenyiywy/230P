# wrds_earnings_baseline (2ab5db1ec2b0)

Selected on validation among delays >= 2 min: entry delay 60 min, horizon close_t0, variant short_only_hedged (decay and capacity use it). Trials counted for the deflated Sharpe: 120.

## Headline (test, after costs)

| variant | net_pnl | net_sharpe | deflated_sharpe | max_drawdown | net_bps_per_trade | est_cost_bps_per_trade | n_trades | hit_rate | payoff_ratio |
|---|---|---|---|---|---|---|---|---|---|
| long_short_hedged | 63,311.192 | 0.736 | 0.070 | -0.059 | 8.571 | 19.735 | 1460 | 0.512 | 0.995 |
| short_only_hedged | 104,314.253 | 1.317 | 0.286 | -0.045 | 18.500 | 19.580 | 1235 | 0.524 | 1.002 |
| long_only_hedged | -41,003.061 | -1.132 | 0.000 | -0.051 | -45.929 | 20.582 | 225 | 0.449 | 0.982 |
| long_only | -46,042.468 | -1.232 | 0.000 | -0.054 | -40.225 | 19.625 | 232 | 0.440 | 1.053 |

## Decay curve (test)

| delay_min | net_bps_per_trade | net_sharpe | n_trades | rank IC |
|---|---|---|---|---|
| 2 | 25.834 | 0.731 | 798 | -0.016 |
| 5 | 20.031 | 0.839 | 966 | 0.057 |
| 10 | 18.117 | 0.794 | 1027 | 0.037 |
| 15 | 25.656 | 0.922 | 1104 | 0.033 |
| 30 | 15.650 | 1.310 | 1147 | 0.039 |
| 60 | 18.500 | 1.317 | 1235 | -0.004 |

## Capacity (test): same strategy at larger capital

| capital | net P&L | net bps/trade | net Sharpe |
|---|---|---|---|
| 1,000,000 | 104,314 | 18.500 | 1.317 |
| 10,000,000 | 1,039,520 | 18.354 | 1.394 |
| 100,000,000 | 7,645,634 | 15.981 | 1.342 |
