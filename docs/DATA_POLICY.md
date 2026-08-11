# Data policy

## Public boundary

The source dataset is licensed Databento `GLBX.MDP3` MBO for CME outright GC. It is not redistributed here. Broker historical data is also excluded.

The public repository includes only:

- source code and configuration without credentials;
- written reports;
- aggregate metrics, parameter summaries and audit summaries;
- selected plots that illustrate already aggregated experiment behavior.

It excludes raw or row-level derivatives capable of materially reconstructing the source stream:

- DBN/Zstandard inputs;
- normalized event files and one-second feature stores;
- Parquet/Arrow/NumPy feature matrices;
- per-attempt targets, predictions and candidate tables;
- per-trade ledgers and event-by-event MTM curves;
- model binaries and training caches.

## Expected private layout

Research scripts generally expect private inputs below `data/` and write generated products below `artifacts/`. Both locations are ignored where appropriate. Exact paths vary by experiment because this repository preserves the evolution of the research code rather than presenting a single production pipeline.

## Time and contract semantics

- Normal MBO records use exchange event time (`ts_event`).
- Snapshot initialization respects the available receive-time ordering needed to seed the book.
- Replay order is not resorted after normalization.
- Contract selection uses information available before the trading day; future daily volume is not used.
- Reset/roll boundaries are explicit and must not be bridged by labels or positions.

## Split semantics

Initial experiments used October–May for training, June for validation and July for testing. Because June and July were inspected repeatedly while hypotheses evolved, they are now development data. Any future claim requires a frozen policy and a genuinely new forward/shadow period.

