# wrds_earnings_baseline (2ab5db1ec2b0)

Selected on validation among delays >= 2 min: entry delay 60 min, horizon close_t0, variant short_only_hedged (decay and capacity use it). Trials counted for the deflated Sharpe: 120.

## Headline (test, after costs)

| variant | net_pnl | net_sharpe | deflated_sharpe | max_drawdown | net_bps_per_trade | est_cost_bps_per_trade | n_trades | hit_rate | payoff_ratio |
|---|---|---|---|---|---|---|---|---|---|
| long_short_hedged | 70,021.068 | 0.787 | 0.083 | -0.058 | 10.439 | 19.170 | 1386 | 0.506 | 1.028 |
| short_only_hedged | 99,092.266 | 1.267 | 0.255 | -0.040 | 27.340 | 18.963 | 1143 | 0.523 | 1.052 |
| long_only_hedged | -29,071.198 | -0.712 | 0.000 | -0.069 | -69.058 | 20.143 | 243 | 0.428 | 0.969 |
| long_only | -28,504.587 | -0.671 | 0.000 | -0.071 | -58.143 | 19.172 | 252 | 0.452 | 0.929 |

## Decay curve (test)

| delay_min | net_bps_per_trade | net_sharpe | n_trades | rank IC |
|---|---|---|---|---|
| 2 | -1.180 | 0.356 | 709 | -0.057 |
| 5 | -5.703 | 0.556 | 868 | 0.031 |
| 10 | 3.231 | 0.370 | 955 | 0.017 |
| 15 | 22.581 | 0.639 | 1018 | 0.029 |
| 30 | 19.141 | 1.143 | 1107 | 0.017 |
| 60 | 27.340 | 1.267 | 1143 | 0.034 |

## Capacity (test): same strategy at larger capital

| capital | net P&L | net bps/trade | net Sharpe |
|---|---|---|---|
| 1,000,000 | 99,092 | 27.340 | 1.267 |
| 10,000,000 | 871,610 | 26.160 | 1.185 |
| 100,000,000 | 7,004,164 | 22.381 | 1.221 |
