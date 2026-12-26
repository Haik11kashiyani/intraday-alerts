# intraday-alerts

Strategy: **Sweep -> Shift -> Gap** (5-minute, buy and sell). Not proven. Places no orders.

1. Actions -> backtest-10-years -> period `tune` (2015-2021). Compare setup A (with zone) and B (without).
2. Pick one. Run period `final` (2022 onwards) once, without changing anything.
3. Pass mark in both: 200+ trades and profit factor above 1.3 after costs.
4. Only if it passes, paper trade: set repo variable `LIVE=1` (setup defaults to A).
