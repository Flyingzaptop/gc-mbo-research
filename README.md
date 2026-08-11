# GC MBO research

Public research archive for event-level CME Gold futures (`GC`) market-by-order experiments built from Databento `GLBX.MDP3` data.

> **Current verdict: `NO_TRADE`.** The repository contains useful infrastructure and several falsified hypotheses, but no strategy with a stable, executable, out-of-sample net edge. Nothing here is authorized for live or demo trading.

## What is included

- Rust L3/MBO replay and conservative FIFO simulation.
- Python feature engineering, VWAP mechanics, ML models, walk-forward evaluation, execution stress and audits.
- Twenty experiment folders with their hypothesis, implementation links, result summaries and compact artifacts.
- Aggregate CSV/JSON results and plots needed to inspect the conclusions.
- Tests for causality, execution state, FIFO behavior, feature construction and policy logic.

## What is deliberately excluded

- Raw Databento, CME and cTrader market data.
- Derived row-level feature matrices, candidate samples, predictions and trade ledgers.
- Model binaries, caches, virtual environments, logs and ZIP bundles.
- Credentials, account identifiers and tokens.

See [data policy](docs/DATA_POLICY.md) and [reproduction notes](docs/REPRODUCING.md).

## Research path

| # | Experiment | Main result |
|---:|---|---|
| 00 | [MBO/L3 reconstruction](experiments/00_data_reconstruction/) | Reusable causal book/BBO infrastructure; not alpha by itself. |
| 01 | [VWAP and broker validation](experiments/01_vwap_reconstruction_and_broker_validation/) | Tick-level plotting removed cadence plateaus; exchange and broker prices must not be treated as identical execution venues. |
| 02 | [VWAP-crossing baseline](experiments/02_vwap_crossing_baseline/) | Simple crossing/mean-reversion entries were timing-sensitive and not robust after executable spread. |
| 03 | [Forward/backward PnL surfaces](experiments/03_forward_backward_pnl_surface/) | Rich teacher target, but predicting a future curve did not establish an executable policy. |
| 04 | [Price–VWAP–function line study](experiments/04_price_vwap_function_line_study/) | Visual relationships generated hypotheses, not a deterministic rule surviving walk-forward. |
| 05 | [Competing risks and survival](experiments/05_competing_risks_and_survival/) | Episode-completion/hazard framing remained unstable. |
| 06 | [Direct PnL and L3 ranking](experiments/06_direct_pnl_and_l3_ranking/) | Extra L3 detail did not produce stable directional ranking. |
| 07 | [U/S/D TCN PoC](experiments/07_usd_tcn_episode_classifier/) | Useful segmentation prototype; labels and 5-minute episodes were too unstable for a trading rule. |
| 08 | [Minute-boundary ML/consensus](experiments/08_minute_boundary_ml_consensus/) | Attractive historical subsets were latency-sensitive and were rejected as deployable candidates. |
| 09 | [15-minute mechanical divergence](experiments/09_mechanical_divergence_15m/) | Projected VWAP predicts VWAP motion well, but not price direction. |
| 10 | [Flat projected 20-minute VWAP](experiments/10_flat_projected_vwap_20m/) | Clean displaced-price states exist several times per day. |
| 11 | [Flat-VWAP reversion](experiments/11_flat_vwap_reversion_20m/) | Both rolling and projected exits lost across train/June/July. |
| 12 | [Deterministic MBO rule discovery](experiments/12_deterministic_mbo_rule_discovery/) | Thousands of causal rule/L3/session tests yielded no confirmed strategy. |
| 13 | [FIFO horizon baseline](experiments/13_fifo_horizon_baseline/) | All tested taker horizons lost; maker result also failed validation. |
| 14 | [Information lifetime](experiments/14_information_lifetime/) | Weak local ranking may exist around 0.5–5 seconds, but no tradable lifetime was established. |
| 15 | [Corrected FIFO and trap-v2](experiments/15_fifo_trap_v2/) | Same-event fill optimism was fixed; trap failed and 30-minute ML candidate remained unsafe. |
| 16 | [FIFO latency stress](experiments/16_fifo_latency_stress/) | Candidate was highly latency/day concentrated; no production case. |
| 17 | [Frozen exits ≤300 seconds](experiments/17_frozen_exit_300s/) | Every July exit at 50 ms was negative; `no_trade` should win. |
| 18 | [Fill-conditional PoC](experiments/18_fill_conditional_poc/) | Fill is predictable; conditional executable PnL is not. `no_trade` won. |
| 19 | [Attempt-EV L2 v4](experiments/19_attempt_ev_l2_v4/) | Alignment/integrity passed, but OOF conditional skill was negative and development gains were non-robust. |

The full chronology, assumptions and why each branch was accepted or rejected are in [EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Core conventions

- Instrument: most-liquid outright `GC`, selected causally using only prior information.
- Primary clock: `ts_event`; snapshots use their available receive-time semantics during initialization.
- Book replay: raw MBO events remain event-level. A one-second stream indexes packets/book state; it is not OHLC aggregation.
- Execution: long buys at Ask and closes at Bid; short sells at Bid and closes at Ask.
- Later CME experiments: one GC contract, variable spread, `$5` round-trip fee, latency and conservative FIFO.
- Earlier CFD diagnostics: fixed `0.01 lot`/1 oz and `$0.25` per side. Their dollar PnL is not comparable to one-GC results.
- Original split: October–May training, June validation, July test. After repeated inspection, June and July are correctly treated as development data, not pristine holdouts.

## Setup

Python 3.12 and a recent Rust toolchain are expected.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
cargo build --release --manifest-path rust\gc-mbo\Cargo.toml
.\.venv\Scripts\python.exe -m pytest
```

Full experiments require separately licensed MBO files and substantial RAM/disk. Some neural and tree workflows optionally use an NVIDIA GPU.

## Repository layout

```text
configs/       frozen research/shadow configurations (no credentials)
docs/          methodology, chronology, data policy and reproduction notes
experiments/   one directory per research branch, with compact results
rust/gc-mbo/   event replay, book reconstruction, FIFO and exact outcome tools
scripts/       experiment entry points, audits and plotting tools
src/gc_mbo/    reusable Python package
tests/         unit and causality tests
```

This is research software, not financial advice. Historical backtests—even exact ones—do not establish future profitability.

