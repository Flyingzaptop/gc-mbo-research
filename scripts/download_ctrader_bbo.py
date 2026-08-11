from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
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
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOAQuoteType
from twisted.internet import defer, reactor
from twisted.internet.task import deferLater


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
    parser.add_argument("--start", required=True, help="Inclusive UTC ISO timestamp")
    parser.add_argument("--end", required=True, help="Exclusive UTC ISO timestamp")
    parser.add_argument("--chunk-hours", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def decode_ticks(ticks, digits: int) -> tuple[np.ndarray, np.ndarray]:
    if not ticks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    timestamps = np.empty(len(ticks), dtype=np.int64)
    prices = np.empty(len(ticks), dtype=np.float64)
    current = int(ticks[0].timestamp)
    current_price = int(ticks[0].tick)
    for index, item in enumerate(ticks):
        if index:
            current += int(item.timestamp)
            current_price += int(item.tick)
        timestamps[index] = current
        prices[index] = round(current_price / 100_000.0, digits)
    order = np.argsort(timestamps, kind="stable")
    return timestamps[order], prices[order]


def merge_pages(pages: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    if not pages:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    timestamps = np.concatenate([page[0] for page in pages])
    prices = np.concatenate([page[1] for page in pages])
    order = np.argsort(timestamps, kind="stable")
    timestamps = timestamps[order]
    prices = prices[order]
    keep = np.r_[timestamps[1:] != timestamps[:-1], True]
    return timestamps[keep], prices[keep]


def build_second_bbo(
    day_start: datetime,
    day_end: datetime,
    bid_ts: np.ndarray,
    bid_px: np.ndarray,
    ask_ts: np.ndarray,
    ask_px: np.ndarray,
) -> pa.Table:
    start_ms = int(day_start.timestamp() * 1000)
    end_ms = int(day_end.timestamp() * 1000)
    seconds_ms = np.arange(start_ms, end_ms, 1000, dtype=np.int64)
    bid_index = np.searchsorted(bid_ts, seconds_ms, side="right") - 1
    ask_index = np.searchsorted(ask_ts, seconds_ms, side="right") - 1
    valid = (bid_index >= 0) & (ask_index >= 0)
    seconds_ms = seconds_ms[valid]
    bid_index = bid_index[valid]
    ask_index = ask_index[valid]
    bids = bid_px[bid_index]
    asks = ask_px[ask_index]
    valid_quotes = asks >= bids
    seconds_ms = seconds_ms[valid_quotes]
    bids = bids[valid_quotes]
    asks = asks[valid_quotes]
    return pa.table(
        {
            "ts_event": pa.array(seconds_ms * 1_000_000, type=pa.int64()),
            "bid": pa.array(bids, type=pa.float64()),
            "ask": pa.array(asks, type=pa.float64()),
            "spread": pa.array(asks - bids, type=pa.float64()),
        }
    )


def main() -> None:
    args = parse_args()
    client_id = required_env("CTRADER_CLIENT_ID")
    client_secret = required_env("CTRADER_CLIENT_SECRET")
    access_token = required_env("CTRADER_ACCESS_TOKEN")
    refresh_token = os.environ.get("CTRADER_REFRESH_TOKEN")
    account_id = int(required_env("CTRADER_ACCOUNT_ID"))
    start = parse_utc(args.start)
    end = parse_utc(args.end)
    if end <= start:
        raise ValueError("--end must be later than --start")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    host = EndPoints.PROTOBUF_LIVE_HOST if args.host == "live" else EndPoints.PROTOBUF_DEMO_HOST
    client = Client(host, EndPoints.PROTOBUF_PORT, TcpProtocol)

    @defer.inlineCallbacks
    def send_historical(request):
        yield deferLater(reactor, REQUEST_PAUSE_SECONDS, lambda: None)
        response = yield client.send(request, responseTimeoutInSeconds=60)
        return extract_response(response)

    @defer.inlineCallbacks
    def fetch_quote(
        symbol_id: int,
        quote_type: int,
        quote_name: str,
        from_ms: int,
        to_ms: int,
        digits: int,
    ):
        pages: list[tuple[np.ndarray, np.ndarray]] = []
        cursor_to = to_ms
        page_number = 0
        while cursor_to >= from_ms:
            request = ProtoOAGetTickDataReq(
                ctidTraderAccountId=account_id,
                symbolId=symbol_id,
                type=quote_type,
                fromTimestamp=from_ms,
                toTimestamp=cursor_to,
            )
            response = yield send_historical(request)
            if page_number == 0 and response.tickData:
                raw_deltas = [int(item.timestamp) for item in response.tickData[1:]]
                print(
                    f"  {quote_name} raw_first_ts={int(response.tickData[0].timestamp)} "
                    f"raw_delta_sum={sum(raw_deltas)} count={len(response.tickData)} "
                    f"has_more={bool(response.hasMore)} "
                    f"raw_ticks={[int(item.tick) for item in response.tickData[:5]]}",
                    flush=True,
                )
            page = decode_ticks(response.tickData, digits)
            if not len(page[0]):
                break
            pages.append(page)
            page_number += 1
            oldest = int(page[0][0])
            if page_number == 1 or page_number % 20 == 0:
                oldest_utc = datetime.fromtimestamp(oldest / 1000, tz=timezone.utc)
                print(
                    f"  {quote_name} page={page_number} ticks={sum(len(p[0]) for p in pages):,} "
                    f"oldest={oldest_utc.isoformat()}",
                    flush=True,
                )
            if not response.hasMore:
                break
            next_cursor = oldest - 1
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
                request = ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token)
                accounts = extract_response((yield client.send(request, responseTimeoutInSeconds=30)))
            selected = next(
                (account for account in accounts.ctidTraderAccount if account.ctidTraderAccountId == account_id),
                None,
            )
            if selected is None:
                raise RuntimeError(f"Account is not available on the {args.host} endpoint")
            request = ProtoOAAccountAuthReq(ctidTraderAccountId=account_id, accessToken=access_token)
            extract_response((yield client.send(request, responseTimeoutInSeconds=30)))

            request = ProtoOASymbolsListReq(ctidTraderAccountId=account_id)
            symbols = extract_response((yield client.send(request, responseTimeoutInSeconds=30)))
            wanted = args.symbol.upper().replace("/", "")
            matches = [
                symbol
                for symbol in symbols.symbol
                if symbol.symbolName.upper().replace("/", "") == wanted
            ]
            if not matches:
                matches = [
                    symbol
                    for symbol in symbols.symbol
                    if "XAU" in symbol.symbolName.upper() or "GOLD" in symbol.symbolName.upper()
                ]
            if not matches:
                raise RuntimeError("No XAU/gold symbol is available on this account")
            light = sorted(matches, key=lambda symbol: (not symbol.enabled, len(symbol.symbolName)))[0]
            request = ProtoOASymbolByIdReq(ctidTraderAccountId=account_id)
            request.symbolId.append(light.symbolId)
            details = extract_response((yield client.send(request, responseTimeoutInSeconds=30)))
            digits = int(details.symbol[0].digits)

            chunk_start = start
            while chunk_start < end:
                chunk_end = min(chunk_start + timedelta(hours=args.chunk_hours), end)
                output = args.output_dir / (
                    f"{light.symbolName.lower()}-{chunk_start:%Y%m%d-%H%M}-"
                    f"{chunk_end:%Y%m%d-%H%M}.bbo.parquet"
                )
                if output.exists() and not args.overwrite:
                    print(f"skip {chunk_start.isoformat()}: exists", flush=True)
                    chunk_start = chunk_end
                    continue
                seed_start = chunk_start - timedelta(minutes=1)
                from_ms = int(seed_start.timestamp() * 1000)
                to_ms = int(chunk_end.timestamp() * 1000) - 1
                bid_ts, bid_px = yield fetch_quote(
                    light.symbolId, ProtoOAQuoteType.BID, "BID", from_ms, to_ms, digits
                )
                ask_ts, ask_px = yield fetch_quote(
                    light.symbolId, ProtoOAQuoteType.ASK, "ASK", from_ms, to_ms, digits
                )
                table = build_second_bbo(
                    chunk_start, chunk_end, bid_ts, bid_px, ask_ts, ask_px
                )
                pq.write_table(table, output, compression="zstd")
                spread = table.column("spread").to_numpy()
                median = float(np.median(spread)) if len(spread) else float("nan")
                print(
                    f"{chunk_start.isoformat()}--{chunk_end.isoformat()}: "
                    f"bid_ticks={len(bid_ts):,} ask_ticks={len(ask_ts):,} "
                    f"seconds={len(table):,} median_spread={median:.4f}",
                    flush=True,
                )
                chunk_start = chunk_end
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
