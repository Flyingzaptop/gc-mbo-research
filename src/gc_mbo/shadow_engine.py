from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .demo_policy import StrictConsensusPolicy
from .execution_state import ExitDecision, FixedHorizonExecutionState
from .minute_policy import EntryDecision
from .risk_gate import ShadowPerformanceGate


@dataclass(frozen=True)
class ShadowStep:
    entry: EntryDecision | None
    exit: ExitDecision | None
    live_entry_gate_open: bool
    trailing_shadow_pnl_usd: float
    shadow_observations: int
    quote_is_fresh: bool


class ShadowTradingEngine:
    """Run the validated policy without sending any broker orders."""

    def __init__(
        self,
        policy: StrictConsensusPolicy,
        execution: FixedHorizonExecutionState,
        performance_gate: ShadowPerformanceGate,
        max_quote_age_ms: int = 3_000,
    ) -> None:
        if max_quote_age_ms < 0:
            raise ValueError("max_quote_age_ms cannot be negative")
        self.policy = policy
        self.execution = execution
        self.performance_gate = performance_gate
        self.max_quote_age_ns = int(max_quote_age_ms) * 1_000_000

    @classmethod
    def from_config(
        cls,
        config_path: Path | str,
        *,
        device: str | torch.device | None = None,
    ) -> "ShadowTradingEngine":
        path = Path(config_path).resolve()
        config = json.loads(path.read_text(encoding="utf-8"))
        commission = config["commission"]
        if commission["type"] != "USD_PER_MILLION_USD":
            raise ValueError("unsupported commission type")
        gate = config["live_entry_gate"]
        if gate.get("reset_policy", "never") != "never":
            raise ValueError("unsupported live_entry_gate reset_policy")
        guards = config.get("execution_guards", {})
        return cls(
            StrictConsensusPolicy.from_config(path, device=device),
            FixedHorizonExecutionState(
                commission_usd_per_million=commission[
                    "rate_usd_per_million_per_side"
                ],
                position_units=commission["position_units"],
            ),
            ShadowPerformanceGate(
                window=gate["shadow_window"],
                require_full_window=gate["requires_full_window"],
                minimum_trailing_pnl_usd=gate[
                    "requires_trailing_net_pnl_above_usd"
                ],
            ),
            max_quote_age_ms=int(guards.get("max_quote_age_ms", 3_000)),
        )

    def step(
        self,
        *,
        ts_ns: int,
        episode_id: int,
        direction: int,
        retrace_ticks: float,
        armed_wait_seconds: float,
        base_features: np.ndarray,
        cadence_sequence: np.ndarray,
        bid: float,
        ask: float,
        bid_ts_ns: int | None = None,
        ask_ts_ns: int | None = None,
    ) -> ShadowStep:
        bid_time = ts_ns if bid_ts_ns is None else int(bid_ts_ns)
        ask_time = ts_ns if ask_ts_ns is None else int(ask_ts_ns)
        quote_is_fresh = (
            0 <= ts_ns - bid_time <= self.max_quote_age_ns
            and 0 <= ts_ns - ask_time <= self.max_quote_age_ns
        )
        if not quote_is_fresh:
            return ShadowStep(
                entry=None,
                exit=None,
                live_entry_gate_open=self.performance_gate.allows_live_entry,
                trailing_shadow_pnl_usd=self.performance_gate.trailing_pnl_usd,
                shadow_observations=self.performance_gate.observation_count,
                quote_is_fresh=False,
            )
        closed = self.execution.try_close(ts_ns=ts_ns, bid=bid, ask=ask)
        if closed is not None:
            self.performance_gate.observe(closed.modeled_net_pnl_usd)

        decision = self.policy.try_entry(
            ts_ns=ts_ns,
            episode_id=episode_id,
            direction=direction,
            retrace_ticks=retrace_ticks,
            armed_wait_seconds=armed_wait_seconds,
            base_features=base_features,
            cadence_sequence=cadence_sequence,
            bid=bid,
            ask=ask,
            position_is_open=self.execution.position_is_open,
        )
        gate_open = self.performance_gate.allows_live_entry
        if decision is not None:
            self.execution.open(decision)

        return ShadowStep(
            entry=decision,
            exit=closed,
            live_entry_gate_open=gate_open,
            trailing_shadow_pnl_usd=self.performance_gate.trailing_pnl_usd,
            shadow_observations=self.performance_gate.observation_count,
            quote_is_fresh=True,
        )
