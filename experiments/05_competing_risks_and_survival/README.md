# 05 — Competing risks and survival

**Hypothesis.** Instead of predicting an exact episode duration, estimate causal hazards for continuation, return/crossing and failure as new structural information arrives.

**Method.** Episode prefixes, survival targets, competing-risk outputs and first-passage diagnostics were evaluated. Completed child/episode state supplied context; future completion facts remained labels only.

**Outcome.** The framing avoided a brittle point-time target, but hazard calibration and policy conversion were not stable enough across months. It remained a research representation rather than an entry/exit rule.

**Code.** [`competing_risks.py`](../../src/gc_mbo/competing_risks.py), [`run_fourth_competing_risks.py`](../../scripts/run_fourth_competing_risks.py), [`run_fifth_survival.py`](../../scripts/run_fifth_survival.py), [`analyze_matched_first_passage.py`](../../scripts/analyze_matched_first_passage.py).

