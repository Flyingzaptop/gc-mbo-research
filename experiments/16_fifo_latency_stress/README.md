# 16 — FIFO latency stress

The frozen score/event set was replayed at 50/100/250/500 ms one-way latency. TTL began after arrival, cancel acknowledgement was delayed, conservative FIFO remained fixed and continuous-event excursions were recomputed.

**Result.** July TTL 0.5 s moved from +$5,770 at 50 ms to −$5,900 at 500 ms; all confidence intervals included zero and results were dominated by a few days. Trap stayed economically near zero with too few targeted maker fills.

See the [full report](results/report.md), [exact summary](results/frozen_ml_latency_summary_exact.csv) and [latency plot](results/frozen_ml_latency_net.png).

**Code.** [`latency_stress_fifo_v2.py`](../../scripts/latency_stress_fifo_v2.py), [`analyze_v2_latency_stress.py`](../../scripts/analyze_v2_latency_stress.py), [`merge_latency_excursions.py`](../../scripts/merge_latency_excursions.py).

