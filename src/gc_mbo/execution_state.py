from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .ctrader_costs import usd_per_million_round_trip_commission
from .minute_policy import EntryDecision, MinuteBoundaryPolicy


@dataclass(frozen=True)
class ExitDecision:
    direction: int
    entry_ts_ns: int
    exit_ts_ns: int
    entry_price: float
    execution_price: float
    gross_pnl_usd: float
    modeled_net_pnl_usd: float


class FixedHorizonExecutionState:
    """Track one 0.01-lot (1 oz) position and close it at its deadline."""

    def __init__(
        self,
        commission_usd_per_million: float = 25.0,
        position_units: float = 1.0,
    ) -> None:
        if commission_usd_per_million < 0:
            raise ValueError("commission cannot be negative")
        if position_units <= 0:
            raise ValueError("position_units must be positive")
        self.commission_usd_per_million = float(commission_usd_per_million)
        self.position_units = float(position_units)
        self.position: EntryDecision | None = None

    @property
    def position_is_open(self) -> bool:
        return self.position is not None

    def open(self, decision: EntryDecision) -> None:
        if self.position is not None:
            raise RuntimeError("a position is already open")
        self.position = decision

    def open_at_fill(
        self,
        decision: EntryDecision,
        *,
        fill_ts_ns: int,
        fill_price: float,
    ) -> EntryDecision:
        """Anchor the fixed horizon to a confirmed broker fill."""
        if fill_ts_ns < decision.entry_ts_ns:
            raise ValueError("fill timestamp cannot precede the signal")
        if not math.isfinite(fill_price) or fill_price <= 0:
            raise ValueError("fill price must be finite and positive")
        horizon_ns = decision.exit_due_ts_ns - decision.entry_ts_ns
        filled = replace(
            decision,
            execution_price=float(fill_price),
            entry_ts_ns=int(fill_ts_ns),
            exit_due_ts_ns=int(fill_ts_ns) + horizon_ns,
        )
        self.open(filled)
        return filled

    def try_close(
        self, *, ts_ns: int, bid: float, ask: float
    ) -> ExitDecision | None:
        position = self.position
        if position is None or ts_ns < position.exit_due_ts_ns:
            return None
        execution_price = MinuteBoundaryPolicy.exit_price(position.direction, bid, ask)
        gross = (
            position.direction
            * (execution_price - position.execution_price)
            * self.position_units
        )
        commission = usd_per_million_round_trip_commission(
            position.execution_price,
            execution_price,
            quantity_units=self.position_units,
            rate_usd_per_million=self.commission_usd_per_million,
        )
        result = ExitDecision(
            direction=position.direction,
            entry_ts_ns=position.entry_ts_ns,
            exit_ts_ns=ts_ns,
            entry_price=position.execution_price,
            execution_price=execution_price,
            gross_pnl_usd=gross,
            modeled_net_pnl_usd=gross - commission,
        )
        self.position = None
        return result
