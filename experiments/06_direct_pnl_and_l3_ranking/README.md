# 06 — Direct PnL and L3 ranking

**Hypothesis.** Direct executable-PnL targets and deeper L3 lifecycle/queue features may rank promising episode states better than hand-built event labels.

**Method.** Direct-PnL training, L3 feature caches and causal ranking protocols used queue age/concentration, refill, cancel/fill lifecycle and local book state. Outputs were evaluated walk-forward rather than by a random split.

**Outcome.** Extra L3 detail described liquidity and execution mechanics, but did not create stable directional ranking. This result motivated the later large deterministic/L3 control in experiment 12.

**Code.** [`run_sixth_direct_pnl.py`](../../scripts/run_sixth_direct_pnl.py), [`run_seventh_l3_ranking.py`](../../scripts/run_seventh_l3_ranking.py), [`l3_research.py`](../../src/gc_mbo/l3_research.py), [`sixth_cache.rs`](../../rust/gc-mbo/src/bin/sixth_cache.rs), [`seventh_l3.rs`](../../rust/gc-mbo/src/bin/seventh_l3.rs).

