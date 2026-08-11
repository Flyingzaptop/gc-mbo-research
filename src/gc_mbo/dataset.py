from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .binary import CADENCE_DTYPE, EVENT_DTYPE, load_cadence, mmap_events

PRICE_SCALE = 1_000_000_000.0
TICK_NANO = 100_000_000.0  # GC tick = 0.10
NS_SECOND = 1_000_000_000
HORIZONS = (15, 30, 60, 120)
ACTION_CODES = np.array([ord(x) for x in "ACMRTFN"], dtype=np.uint8)


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def event_features(events: np.ndarray, decision_ts: int) -> np.ndarray:
    n = len(events)
    if n == 0:
        return np.zeros((0, 30), dtype=np.float32)
    bid = events["bid_px"].astype(np.float64)
    ask = events["ask_px"].astype(np.float64)
    bid_sz = events["bid_size"].astype(np.float64)
    ask_sz = events["ask_size"].astype(np.float64)
    denom = np.maximum(bid_sz + ask_sz, 1.0)
    mid = (bid + ask) * 0.5
    micro = (bid_sz * ask + ask_sz * bid) / denom
    valid_price = np.abs(events["price"].astype(np.float64) - mid) < 1_000 * TICK_NANO
    price_rel = np.where(valid_price, (events["price"] - mid) / TICK_NANO, 0.0)
    session_vwap = np.divide(
        events["session_notional"],
        events["session_volume"],
        out=mid.copy(),
        where=events["session_volume"] > 0,
    )
    ts = events["effective_ts"].astype(np.int64)
    dt = np.diff(ts, prepend=ts[0]).clip(min=0) / 1e6
    age = np.maximum(0.0, (float(decision_ts) - ts.astype(np.float64)) / NS_SECOND)
    delta = events["ts_in_delta"].astype(np.float64)

    numeric = np.column_stack(
        [
            np.log1p(events["size"]),
            np.log1p(bid_sz),
            np.log1p(ask_sz),
            np.log1p(events["bid_count"]),
            np.log1p(events["ask_count"]),
            np.clip((ask - bid) / TICK_NANO, 0, 50),
            np.clip((bid_sz - ask_sz) / denom, -1, 1),
            np.clip((micro - mid) / TICK_NANO, -10, 10),
            np.clip(price_rel, -100, 100),
            np.log1p(dt),
            np.clip(age / 120.0, 0, 2),
            _signed_log1p(delta / 1_000.0),
            np.clip((session_vwap - mid) / TICK_NANO, -100, 100),
        ]
    )
    action = (events["action"][:, None] == ACTION_CODES[None, :]).astype(np.float32)
    side = np.column_stack(
        [events["side"] == ord("B"), events["side"] == ord("A"), events["side"] == ord("N")]
    ).astype(np.float32)
    flags = np.column_stack([((events["flags"] >> bit) & 1) for bit in range(1, 8)]).astype(np.float32)
    return np.nan_to_num(np.column_stack([numeric, action, side, flags]).astype(np.float32))


def _rolling_sum(x: np.ndarray, window: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    idx = np.arange(len(x))
    start = np.maximum(0, idx + 1 - window)
    return cs[idx + 1] - cs[start]


def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    sx = _rolling_sum(x, window)
    sx2 = _rolling_sum(x * x, window)
    count = np.minimum(np.arange(1, len(x) + 1), window)
    return np.sqrt(np.maximum(sx2 / count - (sx / count) ** 2, 0.0))


def cadence_features(rows: np.ndarray) -> np.ndarray:
    bid = rows["bid_px"].astype(np.float64)
    ask = rows["ask_px"].astype(np.float64)
    mid = (bid + ask) * 0.5
    spread = (ask - bid) / TICK_NANO
    cols: list[np.ndarray] = [np.clip(spread, 0, 50)]
    for suffix in ("1", "5", "10"):
        bs = rows[f"bid_size_{suffix}"].astype(np.float64)
        ass = rows[f"ask_size_{suffix}"].astype(np.float64)
        bc = rows[f"bid_count_{suffix}"].astype(np.float64)
        ac = rows[f"ask_count_{suffix}"].astype(np.float64)
        cols.extend([np.log1p(bs), np.log1p(ass), np.log1p(bc), np.log1p(ac), (bs - ass) / np.maximum(bs + ass, 1)])

    bs1 = rows["bid_size_1"].astype(np.float64)
    as1 = rows["ask_size_1"].astype(np.float64)
    micro = (bs1 * ask + as1 * bid) / np.maximum(bs1 + as1, 1)
    cols.append(np.clip((micro - mid) / TICK_NANO, -10, 10))

    add_bid = rows["add_bid"].astype(np.float64)
    add_ask = rows["add_ask"].astype(np.float64)
    cancel_bid = rows["cancel_bid"].astype(np.float64)
    cancel_ask = rows["cancel_ask"].astype(np.float64)
    mod_bid = rows["modify_bid_delta"].astype(np.float64)
    mod_ask = rows["modify_ask_delta"].astype(np.float64)
    trade_buy = rows["trade_buy"].astype(np.float64)
    trade_sell = rows["trade_sell"].astype(np.float64)
    flow_raw = [add_bid, add_ask, cancel_bid, cancel_ask, mod_bid, mod_ask, trade_buy, trade_sell]
    cols.extend([_signed_log1p(x) for x in flow_raw])
    ofi = add_bid - add_ask - cancel_bid + cancel_ask + mod_bid - mod_ask + trade_buy - trade_sell
    cols.extend([_signed_log1p(ofi), (trade_buy - trade_sell) / np.maximum(trade_buy + trade_sell, 1)])
    for name in ("count_add", "count_cancel", "count_modify", "count_trade", "count_fill", "count_all"):
        cols.append(np.log1p(rows[name].astype(np.float64)))

    trade_vol = trade_buy + trade_sell
    packet_vwap = np.divide(rows["trade_notional"], trade_vol, out=mid.copy(), where=trade_vol > 0)
    session_vwap = np.divide(
        rows["session_notional"], rows["session_volume"], out=mid.copy(), where=rows["session_volume"] > 0
    )
    cols.extend(
        [
            np.clip((packet_vwap - mid) / TICK_NANO, -100, 100),
            np.clip((session_vwap - mid) / TICK_NANO, -100, 100),
        ]
    )

    ret_ticks = np.diff(mid, prepend=mid[0]) / TICK_NANO
    for window in (5, 15, 60):
        cols.append(_rolling_std(ret_ticks, window))
        cols.append((mid - np.roll(mid, window)) / TICK_NANO)
        cols[-1][:window] = 0
        v = _rolling_sum(trade_vol, window)
        nv = _rolling_sum(rows["trade_notional"].astype(np.float64), window)
        rvwap = np.divide(nv, v, out=mid.copy(), where=v > 0)
        cols.append(np.clip((rvwap - mid) / TICK_NANO, -100, 100))
        cols.append(_signed_log1p(_rolling_sum(ofi, window)))

    sec_day = (rows["ts"] // NS_SECOND) % 86_400
    angle = 2 * np.pi * sec_day / 86_400
    cols.extend([np.sin(angle), np.cos(angle)])
    return np.nan_to_num(np.column_stack(cols).astype(np.float32))


@dataclass(frozen=True)
class DatasetConfig:
    max_events: int = 2048
    context_seconds: int = 120
    sample_every: int = 5
    max_samples: int | None = None


class MboSequenceDataset(Dataset):
    def __init__(self, event_bin: Path | str, cadence_zst: Path | str, config: DatasetConfig = DatasetConfig()):
        self.events = mmap_events(event_bin)
        self.cadence = load_cadence(cadence_zst)
        self.config = config
        self.sample_indices = self._valid_indices()
        if config.max_samples and len(self.sample_indices) > config.max_samples:
            pick = np.linspace(0, len(self.sample_indices) - 1, config.max_samples, dtype=np.int64)
            self.sample_indices = self.sample_indices[pick]

    def _valid_indices(self) -> np.ndarray:
        c = self.cadence
        ctx = self.config.context_seconds
        max_h = max(HORIZONS)
        if len(c) <= ctx + max_h:
            return np.empty(0, dtype=np.int64)
        idx = np.arange(ctx, len(c) - max_h, self.config.sample_every, dtype=np.int64)
        past = idx - ctx
        future = idx + max_h
        valid = (
            (c["ts"][idx] - c["ts"][past] == ctx * NS_SECOND)
            & (c["ts"][future] - c["ts"][idx] == max_h * NS_SECOND)
            & (c["symbol"][idx] == c["symbol"][past])
            & (c["symbol"][idx] == c["symbol"][future])
            & (c["bid_px"][idx] < c["ask_px"][idx])
        )
        return idx[valid]

    def __len__(self) -> int:
        return len(self.sample_indices)

    def close(self) -> None:
        mmap = getattr(self.events, "_mmap", None)
        if mmap is not None:
            mmap.close()

    def labels_for_indices(self, indices: np.ndarray | None = None) -> np.ndarray:
        idx = self.sample_indices if indices is None else indices
        now_mid = (self.cadence["bid_px"][idx].astype(np.float64) + self.cadence["ask_px"][idx]) * 0.5
        labels = []
        for h in HORIZONS:
            future = idx + h
            future_mid = (self.cadence["bid_px"][future].astype(np.float64) + self.cadence["ask_px"][future]) * 0.5
            delta = (future_mid - now_mid) / TICK_NANO
            labels.append(np.where(delta >= 1, 2, np.where(delta <= -1, 0, 1)))
        return np.column_stack(labels).astype(np.int64)

    def __getitem__(self, item: int):
        i = int(self.sample_indices[item])
        ctx = self.config.context_seconds
        state_rows = self.cadence[i - ctx + 1 : i + 1]
        event_end = int(self.cadence["event_end_idx"][i])
        event_floor = int(self.cadence["event_end_idx"][i - ctx])
        scan_start = max(event_floor, event_end - self.config.max_events * 4)
        raw = self.events[scan_start:event_end]
        raw = raw[(raw["is_snapshot"] == 0) & (raw["book_valid"] == 1)]
        raw = raw[-self.config.max_events :]
        ef = event_features(raw, int(self.cadence["ts"][i]))
        event_tensor = np.zeros((self.config.max_events, ef.shape[1] if len(ef) else 30), dtype=np.float32)
        event_tensor[: len(ef)] = ef
        labels = self.labels_for_indices(np.array([i], dtype=np.int64))[0]
        return (
            torch.from_numpy(event_tensor),
            torch.tensor(max(len(ef), 1), dtype=torch.int64),
            torch.from_numpy(cadence_features(state_rows)),
            torch.from_numpy(labels),
        )
