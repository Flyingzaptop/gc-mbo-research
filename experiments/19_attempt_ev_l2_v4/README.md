# 19 — Direct attempt EV and fill-conditional L2 v4

The final branch aligned the target directly with the passive attempt. Direct rows use zero when no fill occurs and executable net PnL after fill otherwise. A separate two-part branch uses calibrated fill probability times L2 conditional PnL. `no_trade` competes in every sample.

**Integrity.** All 980,161 feature/label rows aligned; unavailable horizons were never silently substituted; reset/EOF force closes were explicit; 9,143 policy-ledger rows had zero overlaps and exact PnL arithmetic.

**Result.** Fill prediction remained useful, but conditional OOF R² was negative, Spearman only 0.012–0.028 and top-decile realized conditional EV stayed negative. Positive 500 ms June/July development cells contradicted OOF and other scenarios. Verdict: `FAIL / NO_TRADE`.

See [resultativity](results/resultativity.md), [OOF metrics](results/conditional_l2_oof_metrics.csv), [fill metrics](results/fill_oof_metrics.csv), [policy aggregate](results/policy_aggregate.csv) and [integrity audit](results/integrity_audit.json).

**Code.** [`attempt_ev.py`](../../src/gc_mbo/attempt_ev.py), [`attempt_targets.rs`](../../rust/gc-mbo/src/bin/attempt_targets.rs), [`build_attempt_target_replay.py`](../../scripts/build_attempt_target_replay.py), [`train_attempt_ev_l2_v4.py`](../../scripts/train_attempt_ev_l2_v4.py), [`audit_attempt_ev_alignment.py`](../../scripts/audit_attempt_ev_alignment.py).

