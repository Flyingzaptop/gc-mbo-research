# 09 — 15-minute rolling vs mechanical VWAP divergence

Projected VWAP estimated the 15-minute rolling VWAP at `t+225s` under flat incoming Mid and a causal recent-volume rate. Signed projection-minus-current lobes defined mechanical episodes.

**Result.** Projection reduced future-VWAP MAE by roughly 50–54%, correlation was 0.74–0.85, and sign accuracy was about 90% when the factual shift exceeded one tick. But price moved in the projected mechanical direction only about 48–49%; it is a line forecast, not standalone price alpha.

See the [full report](results/report.md), [metrics](results/metrics.json) and [plots](results/plots/).

**Code.** [`mechanical_divergence.py`](../../src/gc_mbo/mechanical_divergence.py), [`analyze_mechanical_divergence.py`](../../scripts/analyze_mechanical_divergence.py).

