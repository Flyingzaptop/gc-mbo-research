from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from ctrader_open_api import Client, EndPoints, Protobuf, TcpProtocol
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAAccountAuthReq,
    ProtoOAApplicationAuthReq,
    ProtoOAErrorRes,
    ProtoOAGetAccountListByAccessTokenReq,
    ProtoOASymbolByIdReq,
    ProtoOASymbolsListReq,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import (
    ProtoOACommissionType,
    ProtoOAMinCommissionType,
    ProtoOATradingMode,
)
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


def optional(message, field: str):
    return getattr(message, field) if message.HasField(field) else None


def enum_name(enum, value: int | None) -> str | None:
    return enum.Name(value) if value is not None else None


def normalized_metadata(light, symbol, host: str) -> dict:
    min_volume = optional(symbol, "minVolume")
    step_volume = optional(symbol, "stepVolume")
    max_volume = optional(symbol, "maxVolume")
    lot_size = optional(symbol, "lotSize")
    commission_type = optional(symbol, "commissionType")
    precise_rate = optional(symbol, "preciseTradingCommissionRate")
    precise_minimum = optional(symbol, "preciseMinCommission")

    units_per_lot = lot_size / 100.0 if lot_size is not None else None
    minimum_units = min_volume / 100.0 if min_volume is not None else None
    minimum_lots = (
        min_volume / lot_size
        if min_volume is not None and lot_size not in (None, 0)
        else None
    )
    commission_rate = (
        precise_rate / 100_000.0
        if commission_type == ProtoOACommissionType.PERCENTAGE_OF_VALUE
        and precise_rate is not None
        else precise_rate / 100_000_000.0
        if precise_rate is not None
        else None
    )
    commission_per_side_for_001_lot = (
        commission_rate * 0.01
        if commission_type
        in (
            ProtoOACommissionType.USD_PER_LOT,
            ProtoOACommissionType.QUOTE_CCY_PER_LOT,
        )
        and commission_rate is not None
        else None
    )

    return {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": host,
        "symbol": light.symbolName,
        "symbol_id": int(light.symbolId),
        "digits": int(symbol.digits),
        "pip_position": int(symbol.pipPosition),
        "enabled": bool(light.enabled),
        "trading_mode": enum_name(
            ProtoOATradingMode, optional(symbol, "tradingMode")
        ),
        "short_selling_enabled": optional(symbol, "enableShortSelling"),
        "protocol_volume": {
            "minimum_cents": min_volume,
            "step_cents": step_volume,
            "maximum_cents": max_volume,
            "lot_size_cents": lot_size,
            "minimum_units": minimum_units,
            "units_per_lot": units_per_lot,
            "minimum_lots": minimum_lots,
            "units_for_0_01_lot": units_per_lot * 0.01
            if units_per_lot is not None
            else None,
        },
        "commission": {
            "type": enum_name(ProtoOACommissionType, commission_type),
            "precise_raw": precise_rate,
            "rate_in_declared_units": commission_rate,
            "minimum_type": enum_name(
                ProtoOAMinCommissionType, optional(symbol, "minCommissionType")
            ),
            "minimum_asset": optional(symbol, "minCommissionAsset"),
            "precise_minimum_raw": precise_minimum,
            "minimum_in_declared_asset": precise_minimum / 100_000_000.0
            if precise_minimum is not None
            else None,
            "estimated_per_side_for_0_01_lot": commission_per_side_for_001_lot,
            "usd_per_million_formula_for_0_01_lot": (
                "execution_price * units_for_0_01_lot * rate / 1_000_000 per side"
                if commission_type == ProtoOACommissionType.USD_PER_MILLION_USD
                else None
            ),
        },
        "pnl_conversion_fee_rate_basis_points": optional(
            symbol, "pnlConversionFeeRate"
        ),
        "leverage_id": optional(symbol, "leverageId"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read cTrader symbol metadata without placing orders."
    )
    parser.add_argument("--host", choices=("live", "demo"), required=True)
    parser.add_argument("--symbol", default="XAUUSD")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client_id = required_env("CTRADER_CLIENT_ID")
    client_secret = required_env("CTRADER_CLIENT_SECRET")
    access_token = required_env("CTRADER_ACCESS_TOKEN")
    account_id = int(required_env("CTRADER_ACCOUNT_ID"))
    host = (
        EndPoints.PROTOBUF_LIVE_HOST
        if args.host == "live"
        else EndPoints.PROTOBUF_DEMO_HOST
    )
    client = Client(host, EndPoints.PROTOBUF_PORT, TcpProtocol)

    @defer.inlineCallbacks
    def run(_client):
        try:
            response = yield client.send(
                ProtoOAApplicationAuthReq(
                    clientId=client_id, clientSecret=client_secret
                ),
                responseTimeoutInSeconds=30,
            )
            extract_response(response)

            response = yield client.send(
                ProtoOAGetAccountListByAccessTokenReq(accessToken=access_token),
                responseTimeoutInSeconds=30,
            )
            accounts = extract_response(response)
            selected = next(
                (
                    account
                    for account in accounts.ctidTraderAccount
                    if account.ctidTraderAccountId == account_id
                ),
                None,
            )
            if selected is None:
                raise RuntimeError(f"Account is not available on the {args.host} endpoint")
            if bool(selected.isLive) != (args.host == "live"):
                raise RuntimeError("Account belongs to the other cTrader endpoint")

            response = yield client.send(
                ProtoOAAccountAuthReq(
                    ctidTraderAccountId=account_id, accessToken=access_token
                ),
                responseTimeoutInSeconds=30,
            )
            extract_response(response)

            response = yield client.send(
                ProtoOASymbolsListReq(ctidTraderAccountId=account_id),
                responseTimeoutInSeconds=30,
            )
            symbols = extract_response(response)
            wanted = args.symbol.upper().replace("/", "")
            candidates = [
                item
                for item in symbols.symbol
                if item.symbolName.upper().replace("/", "") == wanted
            ]
            if not candidates:
                raise RuntimeError(f"Symbol {args.symbol!r} is unavailable on this account")
            light = sorted(candidates, key=lambda item: (not item.enabled, item.symbolId))[0]

            request = ProtoOASymbolByIdReq(ctidTraderAccountId=account_id)
            request.symbolId.append(light.symbolId)
            response = yield client.send(request, responseTimeoutInSeconds=30)
            details = extract_response(response)
            if not details.symbol:
                raise RuntimeError("cTrader returned no symbol details")

            output = normalized_metadata(light, details.symbol[0], args.host)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            print(json.dumps(output, indent=2, sort_keys=True))
        finally:
            reactor.stop()

    client.setConnectedCallback(run)
    client.startService()
    reactor.run()


if __name__ == "__main__":
    main()
