# 04 — Price–VWAP–function line study

**Purpose.** Inspect price, VWAP and one derived function at a time across multiple independent fragments before adding more ML features.

The study generated line trios for rolling/session/mechanical VWAP geometry, order flow, imbalance, microprice, volatility and related causal transforms. It was designed to expose deterministic crossings, divergence and lead/lag relations without a trading simulator.

**Outcome.** The images produced useful hypotheses—especially mechanical VWAP projections—but no visually obvious relation became a stable causal rule. Example selection near session VWAP was later shown to create selection bias.

**Code.** [`mbo_lines.py`](../../src/gc_mbo/mbo_lines.py), [`analyze_mbo_lines.py`](../../scripts/analyze_mbo_lines.py), [`plot_mbo_line_trios.py`](../../scripts/plot_mbo_line_trios.py), [`analyze_multiscale_vwap_episodes.py`](../../scripts/analyze_multiscale_vwap_episodes.py).

The original large image bundle is excluded; later representative plots are retained in experiments 09–11.

