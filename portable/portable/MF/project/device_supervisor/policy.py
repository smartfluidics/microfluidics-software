# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetryPolicy:
    """Reconnect/retry policy for one physical channel."""

    max_attempts: int = 3
    settle_s: float = 0.25
    reconnect_on_transient: bool = True

    def __post_init__(self) -> None:
        if int(self.max_attempts) < 1:
            raise ValueError("max_attempts must be >= 1")
        if float(self.settle_s) < 0:
            raise ValueError("settle_s must be >= 0")
