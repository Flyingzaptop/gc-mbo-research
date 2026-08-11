from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from ctrader_open_api import Client, EndPoints, Protobuf, TcpProtocol
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAAccountAuthReq,
    ProtoOAApplicationAuthReq,
    ProtoOAErrorRes,
    ProtoOAGetAccountListByAccessTokenReq,
    ProtoOAGetTrendbarsReq,
    ProtoOASymbolByIdReq,
    ProtoOASymbolsListReq,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOATrendbarPeriod
from twisted.internet import defer, reactor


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
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--chunk-days", type=int, default=3)
    parser.add_argument("--end", help="Exclusive UTC date, YYYY-MM-DD")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client_id = required_env("CTRADER_CLIENT_ID")
    client_secret = required_env("CTRADER_CLIENT_SECRET")
    access_token = required_env("CTRADER_ACCESS_TOKEN")
    account_id = int(required_env("CTRADER_ACCOUNT_ID"))
    end = (
        datetime.strptime(args.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        if args.end
        else datetime.now(timezone.utc)
    )
    start = end - timedelta(days=args.days)
    host = (
        EndPoints.PROTOBUF_LIVE_HOST
        if args.host == "live"
        else EndPoints.PROTOBUF_DEMO_HOST
    )
    client = Client(host, EndPoints.PROTOBUF_PORT, TcpProtocol)

    @defer.inlineCallbacks
    def run(_client):
        try:
            req = ProtoOAApplicationAuthReq(clientId=client_id, clientSecret=client_secret)
            extract_response((yield client.send(req, responseTimeoutInSeconds=30)))

            req = ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token)
            accounts = extract_response((yield client.send(req, responseTimeoutInSeconds=30)))
            selected = next(
                (a for a in accounts.ctidTraderAccount if a.ctidTraderAccountId == account_id),
                None,
            )
            if selected is None:
                raise RuntimeError(f"Account is not available on the {args.host} endpoint")
            if bool(selected.isLive) != (args.host == "live"):
                raise RuntimeError(f"Account belongs to the other cTrader endpoint")

            req = ProtoOAAccountAuthReq(
                ctidTraderAccountId=account_id, accessToken=access_token
            )
            extract_response((yield client.send(req, responseTimeoutInSeconds=30)))

            req = ProtoOASymbolsListReq(ctidTraderAccountId=account_id)
            symbols = extract_response((yield client.send(req, responseTimeoutInSeconds=30)))
            wanted = args.symbol.upper().replace("/", "")
            candidates = [
                s
                for s in symbols.symbol
                if s.symbolName.upper().replace("/", "") == wanted
            ]
            if not candidates:
                candidates = [
                    s
                    for s in symbols.symbol
                    if "XAU" in s.symbolName.upper() or "GOLD" in s.symbolName.upper()
                ]
            if not candidates:
                raise RuntimeError("No XAU/gold symbol is available on this account")
            light = sorted(candidates, key=lambda s: (not s.enabled, len(s.symbolName)))[0]

            req = ProtoOASymbolByIdReq(ctidTraderAccountId=account_id)
            req.symbolId.append(light.symbolId)
            details = extract_response((yield client.send(req, responseTimeoutInSeconds=30)))
            if not details.symbol:
                raise RuntimeError("Could not obtain symbol metadata")
            digits = int(details.symbol[0].digits)

            rows: dict[int, tuple] = {}
            cursor = start
            while cursor < end:
                chunk_end = min(cursor + timedelta(days=args.chunk_days), end)
                req = ProtoOAGetTrendbarsReq(
                    ctidTraderAccountId=account_id,
                    fromTimestamp=int(cursor.timestamp() * 1000),
                    toTimestamp=int(chunk_end.timestamp() * 1000),
                    period=ProtoOATrendbarPeriod.M1,
                    symbolId=light.symbolId,
                    count=5000,
                )
                response = extract_response(
                    (yield client.send(req, responseTimeoutInSeconds=30))
                )
                for bar in response.trendbar:
                    minute = int(bar.utcTimestampInMinutes)
                    low = round(bar.low / 100_000.0, digits)
                    open_ = round((bar.low + bar.deltaOpen) / 100_000.0, digits)
                    close = round((bar.low + bar.deltaClose) / 100_000.0, digits)
                    high = round((bar.low + bar.deltaHigh) / 100_000.0, digits)
                    rows[minute] = (minute, open_, high, low, close, int(bar.volume))
                cursor = chunk_end

            ordered = [rows[k] for k in sorted(rows)]
            table = pa.table(
                {
                    "minute_utc": pa.array([r[0] for r in ordered], type=pa.int64()),
                    "open": pa.array([r[1] for r in ordered], type=pa.float64()),
                    "high": pa.array([r[2] for r in ordered], type=pa.float64()),
                    "low": pa.array([r[3] for r in ordered], type=pa.float64()),
                    "close": pa.array([r[4] for r in ordered], type=pa.float64()),
                    "tick_volume": pa.array([r[5] for r in ordered], type=pa.int64()),
                    "symbol": pa.array([light.symbolName] * len(ordered)),
                }
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, args.output, compression="zstd")
            print(
                f"Downloaded {len(ordered):,} M1 bars for {light.symbolName} "
                f"({args.host}); {start.date()} through {end.date()}"
            )
        except Exception as exc:
            print(str(exc), file=sys.stderr)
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
