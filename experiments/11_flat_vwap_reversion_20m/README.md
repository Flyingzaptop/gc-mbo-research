# 11 — Flat-VWAP reversion diagnostic

The signal combined a flat 20-minute projection fan, a ≥20-tick price displacement and session→rolling→price ordering. Entry occurred only after ten causal seconds; direction was toward VWAP. Rolling and projected crossings were tested as exits with real BBO sides and costs.

**Result.** Both exits lost in train, June and July. Only 8–12% of test crossings occurred within 120 seconds. Rolling VWAP often chased price outward; rare continuations dominated the many small apparent returns. Mechanical exit reduced holding/risk but did not make the entry profitable.

See the [full report](results/report.md), [metrics](results/metrics.json) and [trade examples](results/plots/).

**Code.** [`flat_vwap_reversion.py`](../../src/gc_mbo/flat_vwap_reversion.py), [`evaluate_flat_vwap_reversion.py`](../../scripts/evaluate_flat_vwap_reversion.py).

