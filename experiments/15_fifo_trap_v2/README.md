# 15 — Corrected conservative FIFO and trap-v2

FIFO was fixed so an event that only removes queue ahead cannot fill the virtual order in that same event. Trap-v2 added attacked-level survival, order-ID refill accounting, strict-hold vs break/reclaim states and correct placement at the attacked level.

**Result.** Trap was not a standalone edge. A frozen 100 ms score / TTL 0.5 s / 30-minute hold remained positive in June/July at one latency, but July confidence crossed zero, five best days exceeded total profit, and continuous-event MAE/drawdown was incompatible with small capital. TTL 1 s failed July.

See the [full report](results/report.md), [corrected summaries](results/frozen_ml_summary_exact.csv), [trap matrix](results/trap_v2_maker_matrix.csv) and plots.

**Code.** [`audit_fifo_trap_v2.py`](../../scripts/audit_fifo_trap_v2.py), [`plot_fifo_trap_v2.py`](../../scripts/plot_fifo_trap_v2.py), [`excursion_replay.rs`](../../rust/gc-mbo/src/bin/excursion_replay.rs).

