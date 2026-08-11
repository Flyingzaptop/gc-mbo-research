# 08 — Minute-boundary ML and sequence-model consensus

**Method.** XGBoost minute-boundary expected-PnL models were combined with independent ContextLSTM seeds, GRU/TCN diversity vetoes, wait-floor rules and one-position shadow execution. Historical cTrader BBO repricing tested the correct sides, variable spread and latency.

**Outcome.** Some strict consensus subsets looked profitable historically, but had few trades, material best-day concentration and severe degradation under small timing shifts/continuous gating. June/July reuse and post-hoc waiting filters invalidated a deployment claim. All configurations remain no-order diagnostics.

**Code.** [`minute_policy.py`](../../src/gc_mbo/minute_policy.py), [`train_minute_boundary_regressor.py`](../../scripts/train_minute_boundary_regressor.py), [`walk_forward_lstm_seed_sweep.py`](../../scripts/walk_forward_lstm_seed_sweep.py), [`analyze_consensus_persistence.py`](../../scripts/analyze_consensus_persistence.py), [`evaluate_ctrader_trades.py`](../../scripts/evaluate_ctrader_trades.py).

Frozen historical configurations are under [`configs/`](../../configs/). They are not live policies.

