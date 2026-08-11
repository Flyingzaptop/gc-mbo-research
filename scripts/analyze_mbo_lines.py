from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from gc_mbo.binary import load_cadence, unpack_symbol
from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission
from gc_mbo.dataset import NS_SECOND
from gc_mbo.mbo_lines import TICK_SIZE, MboLines, arm_events, build_mbo_lines


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "artifacts/features"
OUTPUT = ROOT / "artifacts/plots/mbo-line-study"
REPORT = ROOT / "artifacts/reports/mbo_line_study.json"
MONTHS = (202606, 202607)
HORIZON = 120


@dataclass(frozen=True)
class TradeMetrics:
    trades: int
    wins: int
    win_rate_pct: float
    pnl_usd: float
    mean_pnl_usd: float
    median_pnl_usd: float
    max_drawdown_usd: float


def month_path(month: int) -> Path:
    paths = list(FEATURES.glob(f"*{month}01-*.cadence.bin.zst"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one cadence file for {month}, got {paths}")
    return paths[0]


def continuous_candidates(rows: np.ndarray, lines: MboLines) -> np.ndarray:
    candidates = arm_events(rows, lines)
    future = candidates + HORIZON
    valid = (
        (future < len(rows))
        & (rows["ts"][future] - rows["ts"][candidates] == HORIZON * NS_SECOND)
        & (rows["symbol"][future] == rows["symbol"][candidates])
        & lines.valid[future]
    )
    return candidates[valid]


def cumulative_gates(lines: MboLines, candidates: np.ndarray) -> dict[str, np.ndarray]:
    direction = np.sign(lines.vwap_5m[candidates] - lines.mid[candidates])
    rules: list[tuple[str, np.ndarray]] = [
        ("M0 gap only", np.ones(len(candidates), dtype=bool)),
        ("M1 + mechanical catch < 67%", lines.mechanical_catch_fraction[candidates] < 0.67),
        ("M2 + MLOFI/depth", direction * lines.pressure_score[candidates] > 0),
        ("M3 + persistent depth", direction * lines.persistent_score[candidates] > 0),
        (
            "M4 + absorption/replenishment",
            direction * lines.absorption_replenishment_score[candidates] > 0,
        ),
        ("M5 + sweep asymmetry", direction * lines.sweep_score[candidates] > 0),
    ]
    result: dict[str, np.ndarray] = {}
    keep = np.ones(len(candidates), dtype=bool)
    for name, gate in rules:
        keep &= gate
        result[name] = keep.copy()
    return result


def retrace_entries(
    rows: np.ndarray,
    lines: MboLines,
    *,
    retrace_ticks: float,
    arm_ticks: float = 2.0,
) -> np.ndarray:
    gap = (lines.vwap_5m - lines.mid) / TICK_SIZE
    sign = np.zeros(len(rows), dtype=np.int8)
    sign[lines.valid] = np.sign(gap[lines.valid]).astype(np.int8)
    broken = np.r_[
        True,
        (sign[1:] != sign[:-1])
        | (rows["symbol"][1:] != rows["symbol"][:-1])
        | (np.diff(rows["ts"].astype(np.int64)) != NS_SECOND),
    ]
    boundaries = np.r_[np.flatnonzero(broken), len(rows)]
    entries: list[int] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if sign[left] == 0 or right - left < 2:
            continue
        distance = np.abs(gap[left:right])
        armed = np.flatnonzero(distance >= arm_ticks)
        if not len(armed):
            continue
        armed_at = int(armed[0])
        running_max = np.maximum.accumulate(distance[armed_at:])
        eligible = np.flatnonzero(running_max - distance[armed_at:] >= retrace_ticks)
        if not len(eligible):
            continue
        entry = left + armed_at + int(eligible[0])
        future = entry + HORIZON
        if (
            future < len(rows)
            and rows["ts"][future] - rows["ts"][entry] == HORIZON * NS_SECOND
            and rows["symbol"][future] == rows["symbol"][entry]
        ):
            entries.append(entry)
    return np.asarray(entries, dtype=np.int64)


def crossing_exit(lines: MboLines, entry: int, maximum: int = HORIZON) -> int:
    initial = lines.mid[entry] - lines.vwap_5m[entry]
    delta = lines.mid[entry + 1 : entry + maximum + 1] - lines.vwap_5m[entry + 1 : entry + maximum + 1]
    crossed = np.flatnonzero((delta == 0) | (np.sign(delta) != np.sign(initial)))
    return entry + int(crossed[0]) + 1 if len(crossed) else entry + maximum


def trade_pnl(lines: MboLines, entry: int, exit_: int, direction: int) -> float:
    if direction > 0:
        entry_price = lines.ask[entry]
        exit_price = lines.bid[exit_]
        gross = exit_price - entry_price
    else:
        entry_price = lines.bid[entry]
        exit_price = lines.ask[exit_]
        gross = entry_price - exit_price
    commission = usd_per_million_round_trip_commission(
        entry_price, exit_price, quantity_units=1.0, rate_usd_per_million=25.0
    )
    return float(gross - commission)


def backtest(
    lines: MboLines,
    candidates: np.ndarray,
    allowed: np.ndarray,
    exit_mode: str,
) -> TradeMetrics:
    pnl: list[float] = []
    last_exit = -1
    timer = None if exit_mode == "cross_or_120s" else int(exit_mode[:-1])
    for entry in candidates[allowed]:
        entry = int(entry)
        if entry <= last_exit:
            continue
        direction = 1 if lines.vwap_5m[entry] > lines.mid[entry] else -1
        exit_ = (
            crossing_exit(lines, entry)
            if exit_mode == "cross_or_120s"
            else entry + int(timer)
        )
        pnl.append(trade_pnl(lines, entry, exit_, direction))
        last_exit = exit_
    values = np.asarray(pnl, dtype=np.float64)
    if not len(values):
        return TradeMetrics(0, 0, 0, 0, 0, 0, 0)
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    drawdown = peak - equity
    return TradeMetrics(
        trades=len(values),
        wins=int(np.sum(values > 0)),
        win_rate_pct=float(np.mean(values > 0) * 100),
        pnl_usd=float(values.sum()),
        mean_pnl_usd=float(values.mean()),
        median_pnl_usd=float(np.median(values)),
        max_drawdown_usd=float(drawdown.max(initial=0)),
    )


def outcome(lines: MboLines, entry: int) -> tuple[str, int]:
    initial = lines.mid[entry] - lines.vwap_5m[entry]
    exit_ = crossing_exit(lines, entry)
    final_gap = lines.mid[exit_] - lines.vwap_5m[exit_]
    if exit_ == entry + HORIZON and np.sign(final_gap) == np.sign(initial):
        return "no convergence", exit_
    sign = np.sign(initial)
    price_contribution = -sign * (lines.mid[exit_] - lines.mid[entry])
    vwap_contribution = sign * (lines.vwap_5m[exit_] - lines.vwap_5m[entry])
    total = price_contribution + vwap_contribution
    rho = price_contribution / total if abs(total) > 1e-9 else 0.5
    if rho > 0.67:
        return "price-led", exit_
    if rho < 0.33:
        return "VWAP-led", exit_
    return "mutual", exit_


def select_visual_events(candidates: np.ndarray, count: int = 5) -> np.ndarray:
    spaced: list[int] = []
    for index in candidates:
        if not spaced or int(index) - spaced[-1] >= 20 * 60:
            spaced.append(int(index))
    if len(spaced) < count:
        raise RuntimeError("not enough spaced events")
    positions = np.linspace(0, len(spaced) - 1, count, dtype=np.int64)
    return np.asarray(spaced, dtype=np.int64)[positions]


def utc_time(ts_ns: int) -> datetime:
    return datetime.fromtimestamp(ts_ns / 1e9, tz=UTC)


def forward_surface(lines: MboLines, entry: int) -> tuple[np.ndarray, np.ndarray]:
    future = np.arange(entry + 1, entry + HORIZON + 1)
    long_commission = usd_per_million_round_trip_commission(
        lines.ask[entry], lines.bid[future], quantity_units=1.0, rate_usd_per_million=25.0
    )
    short_commission = usd_per_million_round_trip_commission(
        lines.bid[entry], lines.ask[future], quantity_units=1.0, rate_usd_per_million=25.0
    )
    return (
        lines.bid[future] - lines.ask[entry] - long_commission,
        lines.bid[entry] - lines.ask[future] - short_commission,
    )


def plot_event(
    month: int,
    number: int,
    rows: np.ndarray,
    lines: MboLines,
    entry: int,
    gates: dict[str, np.ndarray],
    candidate_position: int,
) -> tuple[Path, dict[str, object]]:
    left, right = entry - 120, entry + 240
    sl = slice(left, right + 1)
    time = [utc_time(int(value)) for value in rows["ts"][sl]]
    event_time = utc_time(int(rows["ts"][entry]))
    event_outcome, event_exit = outcome(lines, entry)
    direction = 1 if lines.vwap_5m[entry] > lines.mid[entry] else -1
    direction_name = "LONG" if direction > 0 else "SHORT"

    figure, axes = plt.subplots(4, 1, figsize=(15, 12), dpi=145)
    price = axes[0]
    price.plot(time, lines.mid[sl], label="Mid", linewidth=1.35, color="#202124")
    price.plot(time, lines.vwap_5m[sl], label="VWAP 5m", linewidth=1.8, color="#6a1b9a")
    price.plot(time, lines.mechanical_vwap_120[sl], label="Mechanical VWAP +120s", linewidth=1.2, linestyle="--", color="#d81b60")
    price.set_ylabel("USD/oz")
    price.set_title(f"{month} event {number}: {direction_name} | {event_outcome} | {event_time:%Y-%m-%d %H:%M:%S} UTC")

    book = axes[1]
    book.plot(time, lines.mid[sl], label="Mid", linewidth=1.1, color="#202124")
    book.plot(time, lines.microprice[sl], label="Microprice", linewidth=0.9)
    book.plot(time, lines.flow_fair_value[sl], label="MLOFI/depth fair", linewidth=1.0)
    book.plot(time, lines.persistent_microprice[sl], label="Persistent-depth micro", linewidth=0.9)
    book.plot(time, lines.liquidity_center[sl], label="Depth-10 liquidity centre", linewidth=0.9)
    book.plot(time, lines.residual_flow_fair_value[sl], label="Residual-flow fair", linewidth=0.9)
    book.set_ylabel("USD/oz")

    score = axes[2]
    score.axhline(0, color="#202124", linewidth=0.7)
    score.plot(time, lines.pressure_score[sl], label="MLOFI/depth")
    score.plot(time, lines.persistent_score[sl], label="Persistent depth")
    score.plot(time, lines.absorption_replenishment_score[sl], label="Absorption/replenishment")
    score.plot(time, lines.sweep_score[sl], label="Sweep asymmetry")
    score.set_ylim(-1.05, 1.05)
    score.set_ylabel("Causal score")

    surface = axes[3]
    long_pnl, short_pnl = forward_surface(lines, entry)
    horizon = np.arange(1, HORIZON + 1)
    surface.axhline(0, color="#202124", linewidth=0.7)
    surface.plot(horizon, long_pnl, label="Forward long PnL", linewidth=1.2)
    surface.plot(horizon, short_pnl, label="Forward short PnL", linewidth=1.2)
    surface.axvline(event_exit - entry, color="#6a1b9a", linestyle="--", linewidth=1, label="Cross/timer exit")
    surface.set_xlabel("Forward horizon, seconds")
    surface.set_ylabel("Net USD / 0.01 lot")

    for axis in axes[:3]:
        axis.axvline(event_time, color="#ef6c00", linestyle="--", linewidth=1.1)
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S", tz=UTC))
    for axis in axes:
        axis.grid(alpha=0.22)
        axis.legend(loc="best", ncol=3, fontsize=8)
    gate_pass = [name for name, mask in gates.items() if bool(mask[candidate_position])]
    axes[2].text(
        0.01,
        0.03,
        f"Passed cumulative stages: {len(gate_pass) - 1}/5 | catch={lines.mechanical_catch_fraction[entry]:.2f}",
        transform=axes[2].transAxes,
        fontsize=9,
    )
    figure.tight_layout()
    path = OUTPUT / f"{month}-{number:02d}-{event_time:%Y%m%d-%H%M%S}.png"
    figure.savefig(path)
    plt.close(figure)
    return path, {
        "month": month,
        "number": number,
        "timestamp": event_time.isoformat(),
        "symbol": unpack_symbol(int(rows["symbol"][entry])),
        "direction": direction_name.lower(),
        "outcome": event_outcome,
        "mechanical_catch_fraction": float(lines.mechanical_catch_fraction[entry]),
        "pressure_score": float(lines.pressure_score[entry]),
        "persistent_score": float(lines.persistent_score[entry]),
        "absorption_replenishment_score": float(lines.absorption_replenishment_score[entry]),
        "sweep_score": float(lines.sweep_score[entry]),
        "passed_stages": gate_pass,
        "image": path.relative_to(ROOT).as_posix(),
    }


def contact_sheet(images: list[Path]) -> Path:
    figure, axes = plt.subplots(5, 2, figsize=(20, 28), dpi=100)
    for axis, path in zip(axes.ravel(), images):
        axis.imshow(plt.imread(path))
        axis.axis("off")
        axis.set_title(path.stem, fontsize=9)
    figure.tight_layout(pad=0.8)
    path = OUTPUT / "contact-sheet.png"
    figure.savefig(path, dpi=100)
    plt.close(figure)
    return path


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for old in OUTPUT.glob("*.png"):
        old.unlink()
    report: dict[str, object] = {
        "design": {
            "selection": "five evenly spaced, >=20-minute-separated 2-tick gap events per month; no outcome cherry-picking",
            "target_splits": {"validation": 202606, "test": 202607},
            "horizon_seconds": HORIZON,
            "execution": "reconstructed Databento GC bid/ask, 0.01 lot=1oz, cTrader $25/$1m/side commission",
            "warning": "persistent-depth and sweep lines are cadence-level proxies, not full per-order survival/sweep reconstruction",
        },
        "months": {},
        "visual_events": [],
    }
    images: list[Path] = []
    for month in MONTHS:
        rows = load_cadence(month_path(month))
        lines = build_mbo_lines(rows)
        candidates = continuous_candidates(rows, lines)
        gates = cumulative_gates(lines, candidates)
        month_results: dict[str, object] = {
            "candidate_events": len(candidates),
            "rules": {},
            "retrace_only": {},
        }
        for name, allowed in gates.items():
            month_results["rules"][name] = {
                mode: asdict(backtest(lines, candidates, allowed, mode))
                for mode in ("30s", "60s", "120s", "cross_or_120s")
            }
        for retrace in (1, 2, 3, 5, 8):
            entries = retrace_entries(rows, lines, retrace_ticks=retrace)
            month_results["retrace_only"][f"{retrace}t"] = {
                mode: asdict(
                    backtest(
                        lines,
                        entries,
                        np.ones(len(entries), dtype=bool),
                        mode,
                    )
                )
                for mode in ("30s", "60s", "120s", "cross_or_120s")
            }
        selected = select_visual_events(candidates)
        positions = np.searchsorted(candidates, selected)
        for local_number, (entry, position) in enumerate(zip(selected, positions), 1):
            path, detail = plot_event(
                month, local_number, rows, lines, int(entry), gates, int(position)
            )
            images.append(path)
            report["visual_events"].append(detail)
        report["months"][str(month)] = month_results
        del rows, lines
    sheet = contact_sheet(images)
    report["contact_sheet"] = sheet.relative_to(ROOT).as_posix()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
