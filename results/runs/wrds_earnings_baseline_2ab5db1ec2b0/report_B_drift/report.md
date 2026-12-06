# wrds_earnings_baseline (2ab5db1ec2b0)

Selected on validation among delays >= 2 min: entry delay 30 min, horizon t3, variant long_short_hedged (decay and capacity use it). Trials counted for the deflated Sharpe: 120.

## Headline (test, after costs)

| variant | net_pnl | net_sharpe | deflated_sharpe | max_drawdown | net_bps_per_trade | est_cost_bps_per_trade | n_trades | hit_rate | payoff_ratio |
|---|---|---|---|---|---|---|---|---|---|
| long_short_hedged | 18,939.014 | 0.226 | 0.013 | -0.073 | 6.803 | 21.708 | 1798 | 0.517 | 0.961 |
| short_only_hedged | 18,939.014 | 0.226 | 0.013 | -0.073 | 6.803 | 21.708 | 1798 | 0.517 | 0.961 |
| long_only_hedged | nan | nan | nan | 0.000 | nan | nan | 0 | nan | nan |
| long_only | nan | nan | nan | 0.000 | nan | nan | 0 | nan | nan |

## Decay curve (test)

| delay_min | net_bps_per_trade | net_sharpe | n_trades | rank IC |
|---|---|---|---|---|
| 2 | 19.564 | 1.212 | 1385 | -0.056 |
| 5 | 13.644 | 1.155 | 1598 | -0.045 |
| 10 | 11.814 | 0.494 | 1648 | -0.040 |
| 15 | 1.853 | 0.630 | 1779 | -0.065 |
| 30 | 6.803 | 0.226 | 1798 | -0.089 |
| 60 | 12.005 | 0.217 | 1650 | -0.044 |

## Capacity (test): same strategy at larger capital

| capital | net P&L | net bps/trade | net Sharpe |
|---|---|---|---|
| 1,000,000 | 18,939 | 6.803 | 0.226 |
| 10,000,000 | 499,838 | 2.334 | 0.764 |
| 100,000,000 | 6,001,645 | -4.865 | 1.615 |
