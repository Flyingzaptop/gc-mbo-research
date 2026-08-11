from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class ShadowPerformanceGate:
    """Disable new live entries when recent shadow outcomes lose money.

    Shadow observations continue while live entries are disabled, allowing the gate
    to recover without changing or retraining the trading policy.
    """

    window: int = 20
    require_full_window: bool = True
    minimum_trailing_pnl_usd: float = 0.0
    _outcomes: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        if self.window <= 0:
            raise ValueError("window must be positive")
        self._outcomes = deque(maxlen=self.window)

    def observe(self, net_pnl_usd: float) -> None:
        self._outcomes.append(float(net_pnl_usd))

    @property
    def trailing_pnl_usd(self) -> float:
        return sum(self._outcomes)

    @property
    def observation_count(self) -> int:
        return len(self._outcomes)

    @property
    def allows_live_entry(self) -> bool:
        if self.require_full_window and len(self._outcomes) < self.window:
            return False
        return (
            bool(self._outcomes)
            and self.trailing_pnl_usd > self.minimum_trailing_pnl_usd
        )
