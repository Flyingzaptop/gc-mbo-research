from ctrader_open_api.messages.OpenApiModelMessages_pb2 import (
    ProtoOACommissionType,
    ProtoOALightSymbol,
    ProtoOASymbol,
)

from scripts.inspect_ctrader_symbol import normalized_metadata


def test_normalized_metadata_converts_cents_and_precise_commission() -> None:
    light = ProtoOALightSymbol(
        symbolId=41,
        symbolName="XAUUSD",
        enabled=True,
    )
    symbol = ProtoOASymbol(
        symbolId=41,
        digits=2,
        pipPosition=2,
        minVolume=100,
        stepVolume=100,
        maxVolume=1_000_000,
        lotSize=10_000,
        commissionType=ProtoOACommissionType.USD_PER_MILLION_USD,
        preciseTradingCommissionRate=2_500_000_000,
    )
    result = normalized_metadata(light, symbol, "demo")
    assert result["protocol_volume"]["minimum_lots"] == 0.01
    assert result["protocol_volume"]["units_for_0_01_lot"] == 1.0
    assert result["commission"]["rate_in_declared_units"] == 25.0
    assert result["commission"]["type"] == "USD_PER_MILLION_USD"
