# 00 — Event-level MBO/L3 reconstruction

**Purpose.** Rebuild the active outright GC book from Databento MBO events without converting the source into candles.

**Implementation.** Rust replays order IDs and book actions, maintains BBO/L3 state, preserves exchange event order and exposes exact as-of BBO tools. Contract selection and reset boundaries are handled causally. The separate one-second representation points to raw packets and book state; it is not OHLC aggregation.

**Outcome.** Reconstruction became shared infrastructure for all later features, labels, FIFO simulation and continuous-event MFE/MAE. It is not a trading signal by itself.

**Code.** [`book.rs`](../../rust/gc-mbo/src/book.rs), [`main.rs`](../../rust/gc-mbo/src/main.rs), [`asof_bbo.rs`](../../rust/gc-mbo/src/bin/asof_bbo.rs), [`dataset.py`](../../src/gc_mbo/dataset.py), [`audit_timestamp_semantics.py`](../../scripts/audit_timestamp_semantics.py).

Raw and normalized event outputs are intentionally not published.

