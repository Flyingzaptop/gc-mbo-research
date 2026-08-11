# 10 — Flat projected 20-minute VWAP states

**Screen.** For ten consecutive seconds, price is at least 20 ticks from rolling VWAP while every flat-Mid projection endpoint at +60/+120/+180/+240/+300 seconds remains within one tick of the current rolling line.

**Result.** These states exist about 6.6–9.4 times per active day, with median 14–16 second segment duration. This established a clean universe for testing return-to-reference, but did not itself imply reversion.

See the [full report](results/report.md), [metrics](results/metrics.json) and [examples](results/plots/).

**Code.** [`analyze_flat_projected_vwap.py`](../../scripts/analyze_flat_projected_vwap.py), [`plot_mbo_line_trios.py`](../../scripts/plot_mbo_line_trios.py).

