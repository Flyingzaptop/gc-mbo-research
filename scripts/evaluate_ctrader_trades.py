from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from ctrader_open_api import Client, EndPoints, Protobuf, TcpProtocol
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAAccountAuthReq,
    ProtoOAApplicationAuthReq,
    ProtoOAErrorRes,
    ProtoOAGetAccountListByAccessTokenReq,
    ProtoOAGetTickDataReq,
    ProtoOARefreshTokenReq,
    ProtoOASymbolByIdReq,
    ProtoOASymbolsListReq,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import (
    ProtoOACommissionType,
    ProtoOAQuoteType,
)
from twisted.internet import defer, reactor
from twisted.internet.task import deferLater

from download_ctrader_bbo import decode_ticks, merge_pages
from gc_mbo.ctrader_costs import usd_per_million_round_trip_commission


REQUEST_PAUSE_SECONDS = 0.22


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def extract_response(message):
    payload = Protobuf.extract(message)
    if message.payloadType == ProtoOAErrorRes().payloadType:
        raise RuntimeError(f"cTrader API error: {payload.errorCode}: {payload.description}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", choices=("live", "demo"), required=True)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--trades", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merge-gap-seconds", type=int, default=300)
    parser.add_argument("--max-window-seconds", type=int, default=600)
    parser.add_argument("--latency-ms", type=int, default=0)
    parser.add_argument("--entry-latency-ms", type=int)
    parser.add_argument("--exit-latency-ms", type=int)
    parser.add_argument("--size-lots", type=float, default=0.01)
    return parser.parse_args()


def target_times_ms(
    entry_ts_ns: np.ndarray,
    exit_ts_ns: np.ndarray,
    *,
    entry_latency_ms: int,
    exit_latency_ms: int,
) -> np.ndarray:
    return np.ravel(
        np.column_stack(
            [
                entry_ts_ns // 1_000_000 + entry_latency_ms,
                exit_ts_ns // 1_000_000 + exit_latency_ms,
            ]
        )
    )


def windows_for_targets(
    targets_ms: np.ndarray, merge_gap_ms: int, max_window_ms: int
) -> list[tuple[int, int, np.ndarray]]:
    order = np.argsort(targets_ms)
    sorted_targets = targets_ms[order]
    windows: list[tuple[int, int, np.ndarray]] = []
    left = 0
    for index in range(1, len(sorted_targets)):
        gap = int(sorted_targets[index] - sorted_targets[index - 1])
        span = int(sorted_targets[index] - sorted_targets[left])
        if gap > merge_gap_ms or span > max_window_ms:
            windows.append((int(sorted_targets[left]), int(sorted_targets[index - 1]), order[left:index]))
            left = index
    windows.append((int(sorted_targets[left]), int(sorted_targets[-1]), order[left:]))
    return windows


def main() -> None:
    args = parse_args()
    client_id = required_env("CTRADER_CLIENT_ID")
    client_secret = required_env("CTRADER_CLIENT_SECRET")
    access_token = required_env("CTRADER_ACCESS_TOKEN")
    refresh_token = os.environ.get("CTRADER_REFRESH_TOKEN")
    account_id = int(required_env("CTRADER_ACCOUNT_ID"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trades = pl.concat([pl.read_parquet(path) for path in args.trades]).sort("entry_ts")
    if "split" not in trades.columns:
        trades = trades.with_columns(pl.lit("all").alias("split"))
    entry_ts = trades["entry_ts"].to_numpy().astype(np.int64)
    exit_ts = trades["exit_ts"].to_numpy().astype(np.int64)
    entry_latency_ms = (
        args.latency_ms if args.entry_latency_ms is None else args.entry_latency_ms
    )
    exit_latency_ms = (
        args.latency_ms if args.exit_latency_ms is None else args.exit_latency_ms
    )
    targets_ms = target_times_ms(
        entry_ts,
        exit_ts,
        entry_latency_ms=entry_latency_ms,
        exit_latency_ms=exit_latency_ms,
    )
    windows = windows_for_targets(
        targets_ms,
        args.merge_gap_seconds * 1000,
        args.max_window_seconds * 1000,
    )
    bid_at = np.full(len(targets_ms), np.nan)
    ask_at = np.full(len(targets_ms), np.nan)
    bid_age = np.full(len(targets_ms), -1, dtype=np.int64)
    ask_age = np.full(len(targets_ms), -1, dtype=np.int64)
    host = EndPoints.PROTOBUF_LIVE_HOST if args.host == "live" else EndPoints.PROTOBUF_DEMO_HOST
    client = Client(host, EndPoints.PROTOBUF_PORT, TcpProtocol)

    @defer.inlineCallbacks
    def send_historical(request):
        yield deferLater(reactor, REQUEST_PAUSE_SECONDS, lambda: None)
        response = yield client.send(request, responseTimeoutInSeconds=60)
        return extract_response(response)

    @defer.inlineCallbacks
    def fetch_quote(symbol_id: int, quote_type: int, from_ms: int, to_ms: int, digits: int):
        pages: list[tuple[np.ndarray, np.ndarray]] = []
        cursor_to = to_ms
        while cursor_to >= from_ms:
            request = ProtoOAGetTickDataReq(
                ctidTraderAccountId=account_id,
                symbolId=symbol_id,
                type=quote_type,
                fromTimestamp=from_ms,
                toTimestamp=cursor_to,
            )
            response = yield send_historical(request)
            page = decode_ticks(response.tickData, digits)
            if not len(page[0]):
                break
            pages.append(page)
            if not response.hasMore:
                break
            next_cursor = int(page[0][0]) - 1
            if next_cursor >= cursor_to:
                raise RuntimeError("Historical tick pagination made no progress")
            cursor_to = next_cursor
        return merge_pages(pages)

    @defer.inlineCallbacks
    def run(_client):
        nonlocal access_token
        try:
            request = ProtoOAApplicationAuthReq(clientId=client_id, clientSecret=client_secret)
            extract_response((yield client.send(request, responseTimeoutInSeconds=30)))
            try:
                request = ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token)
                accounts = extract_response((yield client.send(request, responseTimeoutInSeconds=30)))
            except RuntimeError:
                if not refresh_token:
                    raise
                refreshed = extract_response(
                    (yield client.send(ProtoOARefreshTokenReq(refreshToken=refresh_token), responseTimeoutInSeconds=30))
                )
                access_token = refreshed.accessToken
                accounts = extract_response(
                    (
                        yield client.send(
                            ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token),
                            responseTimeoutInSeconds=30,
                        )
                    )
                )
            selected = next(
                (account for account in accounts.ctidTraderAccount if account.ctidTraderAccountId == account_id),
                None,
            )
            if selected is None:
                raise RuntimeError(f"Account is not available on the {args.host} endpoint")
            extract_response(
                (
                    yield client.send(
                        ProtoOAAccountAuthReq(
                            ctidTraderAccountId=account_id, accessToken=access_token
                        ),
                        responseTimeoutInSeconds=30,
                    )
                )
            )
            symbols = extract_response(
                (
                    yield client.send(
                        ProtoOASymbolsListReq(ctidTraderAccountId=account_id),
                        responseTimeoutInSeconds=30,
                    )
                )
            )
            wanted = args.symbol.upper().replace("/", "")
            matches = [
                symbol
                for symbol in symbols.symbol
                if symbol.symbolName.upper().replace("/", "") == wanted
            ]
            if not matches:
                raise RuntimeError(f"Symbol not found: {args.symbol}")
            light = sorted(matches, key=lambda symbol: (not symbol.enabled, len(symbol.symbolName)))[0]
            request = ProtoOASymbolByIdReq(ctidTraderAccountId=account_id)
            request.symbolId.append(light.symbolId)
            details = extract_response((yield client.send(request, responseTimeoutInSeconds=30)))
            symbol = details.symbol[0]
            digits = int(symbol.digits)
            commission_type = symbol.commissionType
            if commission_type != ProtoOACommissionType.USD_PER_MILLION_USD:
                raise RuntimeError(
                    f"Unsupported commission type for USD evaluator: {commission_type}"
                )
            commission_rate = symbol.preciseTradingCommissionRate / 100_000_000.0
            lot_size_units = symbol.lotSize / 100.0
            position_units = lot_size_units * args.size_lots

            for number, (first_ms, last_ms, target_indices) in enumerate(windows, 1):
                from_ms = first_ms - 60_000
                to_ms = last_ms + 1_000
                bid_ts, bid_px = yield fetch_quote(
                    light.symbolId, ProtoOAQuoteType.BID, from_ms, to_ms, digits
                )
                ask_ts, ask_px = yield fetch_quote(
                    light.symbolId, ProtoOAQuoteType.ASK, from_ms, to_ms, digits
                )
                requested = targets_ms[target_indices]
                bi = np.searchsorted(bid_ts, requested, side="right") - 1
                ai = np.searchsorted(ask_ts, requested, side="right") - 1
                valid = (bi >= 0) & (ai >= 0)
                valid_targets = target_indices[valid]
                bid_at[valid_targets] = bid_px[bi[valid]]
                ask_at[valid_targets] = ask_px[ai[valid]]
                bid_age[valid_targets] = requested[valid] - bid_ts[bi[valid]]
                ask_age[valid_targets] = requested[valid] - ask_ts[ai[valid]]
                if number == 1 or number % 20 == 0 or number == len(windows):
                    print(
                        f"window={number}/{len(windows)} targets={len(target_indices)} "
                        f"valid={int(valid.sum())}",
                        flush=True,
                    )

            entry_bid = bid_at[0::2]
            entry_ask = ask_at[0::2]
            exit_bid = bid_at[1::2]
            exit_ask = ask_at[1::2]
            direction = trades["direction"].to_numpy()
            execution_entry = np.where(direction > 0, entry_ask, entry_bid)
            execution_exit = np.where(direction > 0, exit_bid, exit_ask)
            gross_pnl = direction * (execution_exit - execution_entry) * position_units
            commission = usd_per_million_round_trip_commission(
                execution_entry,
                execution_exit,
                quantity_units=position_units,
                rate_usd_per_million=commission_rate,
            )
            net_pnl = gross_pnl - commission
            enriched = trades.with_columns(
                pl.Series("ctrader_entry_bid", entry_bid),
                pl.Series("ctrader_entry_ask", entry_ask),
                pl.Series("ctrader_exit_bid", exit_bid),
                pl.Series("ctrader_exit_ask", exit_ask),
                pl.Series("ctrader_entry_px", execution_entry),
                pl.Series("ctrader_exit_px", execution_exit),
                pl.Series("ctrader_entry_spread", entry_ask - entry_bid),
                pl.Series("ctrader_exit_spread", exit_ask - exit_bid),
                pl.Series("ctrader_gross_pnl_usd", gross_pnl),
                pl.Series("ctrader_commission_usd", commission),
                pl.Series("ctrader_net_pnl_usd", net_pnl),
                pl.Series("entry_bid_age_ms", bid_age[0::2]),
                pl.Series("entry_ask_age_ms", ask_age[0::2]),
                pl.Series("exit_bid_age_ms", bid_age[1::2]),
                pl.Series("exit_ask_age_ms", ask_age[1::2]),
            )
            enriched.write_parquet(args.output_dir / "ctrader_trades.parquet")
            report = {
                "symbol": light.symbolName,
                "quote_source": "cTrader historical BID/ASK ticks",
                "commission_type": "USD_PER_MILLION_USD",
                "commission_rate_usd_per_million_per_side": commission_rate,
                "size_lots": args.size_lots,
                "position_units": position_units,
                "entry_latency_ms": entry_latency_ms,
                "exit_latency_ms": exit_latency_ms,
                "windows": len(windows),
                "trades": len(trades),
                "missing_quotes": int(np.isnan(net_pnl).sum()),
                "splits": {},
            }
            for split in enriched["split"].unique().sort().to_list():
                frame = enriched.filter(pl.col("split") == split)
                pnl = frame["ctrader_net_pnl_usd"].drop_nulls().to_numpy()
                pnl = pnl[np.isfinite(pnl)]
                positive = float(pnl[pnl > 0].sum())
                negative = float(-pnl[pnl < 0].sum())
                report["splits"][split] = {
                    "trades": len(pnl),
                    "net_pnl_usd": float(pnl.sum()),
                    "final_bank": float(1_000 + pnl.sum()),
                    "win_rate_pct": float((pnl > 0).mean() * 100),
                    "average_pnl_usd": float(pnl.mean()),
                    "profit_factor": positive / negative if negative else None,
                    "median_entry_spread_usd": float(frame["ctrader_entry_spread"].median()),
                    "median_exit_spread_usd": float(frame["ctrader_exit_spread"].median()),
                    "max_quote_age_ms": int(
                        frame.select(
                            pl.max_horizontal(
                                "entry_bid_age_ms",
                                "entry_ask_age_ms",
                                "exit_bid_age_ms",
                                "exit_ask_age_ms",
                            ).max()
                        ).item()
                    ),
                }
            (args.output_dir / "ctrader_metrics.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            print(json.dumps(report, indent=2), flush=True)
        except Exception as exc:
            print(str(exc), file=sys.stderr, flush=True)
            reactor.exitCode = 1
        finally:
            client.stopService()
            reactor.stop()

    client.setConnectedCallback(run)
    client.startService()
    reactor.run()
    raise SystemExit(getattr(reactor, "exitCode", 0))


if __name__ == "__main__":
    main()
