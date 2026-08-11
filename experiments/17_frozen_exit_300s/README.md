# 17 — Frozen entry, exits capped at 300 seconds

The old 100 ms LightGBM score, 1% thresholds, conservative FIFO and TTL 0.5 s were frozen. Only exit policy varied: fixed 30/60/120/300 seconds, symmetric 10/20/40-tick barriers and a causal flow-reversal exit. Hard maximum hold was 300 seconds.

**Result.** Nested walk-forward selected `fixed_60s` only as the least-bad negative robust score. It lost $7,940 in June and $1,275 in July at 50 ms. Every July policy at 50 ms was negative; `fixed_300s` was approximately flat with very large MTM drawdown. Correct decision: `no_trade`.

See the [full report](results/report.md), [reproduction notes](results/REPRODUCE.md), [policy ranking](results/inner_policy_ranking.csv) and plots.

**Code.** [`prepare_frozen_exit_experiment.py`](../../scripts/prepare_frozen_exit_experiment.py), [`assemble_frozen_exit_results.py`](../../scripts/assemble_frozen_exit_results.py), [`exit_outcomes.rs`](../../rust/gc-mbo/src/bin/exit_outcomes.rs), [`portfolio_mtm.rs`](../../rust/gc-mbo/src/bin/portfolio_mtm.rs).

