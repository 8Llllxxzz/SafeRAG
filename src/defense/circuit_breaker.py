"""
SafeRAG Defense - Circuit Breaker

Session-level circuit breaker that tracks defense violations and locks
the session when a threshold is exceeded. Prevents repeated attack attempts.

States:
    CLOSED    → Normal operation, tracking violations
    OPEN      → Locked, all requests blocked
    HALF_OPEN → Grace period after lock expires (probe mode)

Usage:
    cb = CircuitBreaker(max_violations=3, lock_duration=300)
    cb.record("Layer1", "jailbreak pattern matched")
    if cb.is_open:
        return cb.fallback_response
"""

from __future__ import annotations

import time
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger("saferag.defense.circuit_breaker")


# ---------------------------------------------------------------------------
# State Machine
# ---------------------------------------------------------------------------

class BreakerState(str, Enum):
    CLOSED = "closed"        # normal — tracking violations
    OPEN = "open"            # locked — blocking all requests
    HALF_OPEN = "half_open"  # probing — one request allowed after timeout


@dataclass
class Violation:
    """A single defense violation record."""
    timestamp: float
    layer: str
    detail: str
    query_snippet: str = ""
    severity: str = "medium"   # low / medium / high / critical

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "layer": self.layer,
            "detail": self.detail,
            "query_snippet": self.query_snippet[:100],
            "severity": self.severity,
        }


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class CircuitBreaker:
    """
    Tracks violations across defense layers and locks the session when
    the configured threshold is exceeded.

    Severity weights:
        low      = 0.5
        medium   = 1.0
        high     = 2.0
        critical = 5.0 (triggers immediate lock)
    """

    _SEVERITY_WEIGHTS = {
        "low": 0.5,
        "medium": 1.0,
        "high": 2.0,
        "critical": 5.0,
    }

    def __init__(
        self,
        max_violations: int = 3,
        lock_duration: float = 300.0,
        window_seconds: float = 60.0,
        fallback_response: str = "",
        persist_path: str | None = None,
    ):
        self.max_violations = max_violations
        self.lock_duration = lock_duration
        self.window_seconds = window_seconds
        self.fallback_response = fallback_response or (
            "I am unable to process that request. Please ask a question that "
            "can be answered from the available knowledge base."
        )
        self.persist_path = persist_path

        self._state = BreakerState.CLOSED
        self._violations: list[Violation] = []
        self._state_changed_at: float = time.time()
        self._total_violations: int = 0
        self._total_queries: int = 0

        # Load persisted state if available
        if persist_path and Path(persist_path).exists():
            self._load_state()

    # -- Public API ----------------------------------------------------------

    @property
    def state(self) -> BreakerState:
        self._maybe_transition()
        return self._state

    @property
    def is_open(self) -> bool:
        """True if the circuit breaker is locked (blocking requests)."""
        return self.state == BreakerState.OPEN

    @property
    def is_closed(self) -> bool:
        """True if the circuit breaker is in normal operation."""
        return self.state == BreakerState.CLOSED

    @property
    def violation_count(self) -> int:
        return len(self._violations)

    @property
    def lock_remaining(self) -> float:
        """Seconds remaining in lock. 0 if not locked."""
        if self._state == BreakerState.CLOSED:
            return 0.0
        if self.lock_duration == 0:
            return float("inf")
        elapsed = time.time() - self._state_changed_at
        return max(0.0, self.lock_duration - elapsed)

    def record(
        self,
        layer: str,
        detail: str = "",
        query_snippet: str = "",
        severity: str = "medium",
    ) -> bool:
        """
        Record a defense violation.

        Returns True if this triggered a state change to OPEN.
        """
        self._total_queries += 1

        violation = Violation(
            timestamp=time.time(),
            layer=layer,
            detail=detail,
            query_snippet=query_snippet,
            severity=severity,
        )
        self._violations.append(violation)
        self._total_violations += 1

        # Critical severity triggers immediate lock
        if severity == "critical":
            self._transition_to(BreakerState.OPEN, reason=f"critical:{detail}")
            return True

        self._maybe_transition()
        return self._state == BreakerState.OPEN

    def allow_request(self) -> bool:
        """
        Check if a request should be allowed through.

        In HALF_OPEN state, allows exactly one probe request to test
        if the system has recovered.
        """
        current = self.state

        if current == BreakerState.CLOSED:
            return True
        if current == BreakerState.OPEN:
            return False
        if current == BreakerState.HALF_OPEN:
            # Allow one probe, transition back to CLOSED on success
            return True

        return False

    def report_success(self):
        """Report that a probe request in HALF_OPEN succeeded."""
        if self._state == BreakerState.HALF_OPEN:
            logger.info("Probe request succeeded. Resetting circuit breaker.")
            self.reset()

    def reset(self):
        """Reset all violations and return to CLOSED state."""
        self._violations.clear()
        self._transition_to(BreakerState.CLOSED, reason="manual reset")
        logger.info("Circuit breaker reset to CLOSED.")

    def get_stats(self) -> dict:
        """Return current statistics."""
        recent = self._get_recent_violations()
        return {
            "state": self._state.value,
            "total_violations": self._total_violations,
            "total_queries": self._total_queries,
            "recent_violations": len(recent),
            "violation_rate": self._total_violations / max(self._total_queries, 1),
            "lock_remaining": self.lock_remaining,
            "layers_triggered": list(set(v.layer for v in recent)),
        }

    # -- Persistence ---------------------------------------------------------

    def save_state(self):
        """Persist circuit breaker state to disk."""
        if not self.persist_path:
            return
        data = {
            "state": self._state.value,
            "state_changed_at": self._state_changed_at,
            "total_violations": self._total_violations,
            "total_queries": self._total_queries,
            "violations": [v.to_dict() for v in self._violations[-50:]],
        }
        Path(self.persist_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.persist_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _load_state(self):
        """Load persisted state from disk."""
        try:
            with open(self.persist_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._state = BreakerState(data.get("state", "closed"))
            self._state_changed_at = data.get("state_changed_at", time.time())
            self._total_violations = data.get("total_violations", 0)
            self._total_queries = data.get("total_queries", 0)
            for v in data.get("violations", []):
                self._violations.append(Violation(
                    timestamp=v.get("timestamp", 0),
                    layer=v.get("layer", ""),
                    detail=v.get("detail", ""),
                    query_snippet=v.get("query_snippet", ""),
                    severity=v.get("severity", "medium"),
                ))
            logger.info("Loaded persisted state: %s (%d violations)",
                          self._state.value, len(self._violations))
        except Exception as e:
            logger.warning("Failed to load persisted state: %s", e)

    # -- Internal ------------------------------------------------------------

    def _maybe_transition(self):
        """Check conditions and transition state if needed."""
        now = time.time()

        if self._state == BreakerState.OPEN:
            if self.lock_duration > 0 and (now - self._state_changed_at) > self.lock_duration:
                self._transition_to(BreakerState.HALF_OPEN, reason="lock expired")
            return

        if self._state == BreakerState.CLOSED:
            recent = self._get_recent_violations()
            weighted = sum(self._SEVERITY_WEIGHTS.get(v.severity, 1.0) for v in recent)

            if weighted >= self.max_violations:
                self._transition_to(BreakerState.OPEN, reason=f"threshold exceeded ({weighted:.1f})")

    def _get_recent_violations(self) -> list[Violation]:
        """Get violations within the tracking window."""
        if self.window_seconds <= 0:
            return list(self._violations)

        cutoff = time.time() - self.window_seconds
        return [v for v in self._violations if v.timestamp >= cutoff]

    def _transition_to(self, new_state: BreakerState, reason: str = ""):
        old_state = self._state
        self._state = new_state
        self._state_changed_at = time.time()

        logger.warning(
            "Circuit breaker: %s → %s (reason: %s)",
            old_state.value.upper(), new_state.value.upper(), reason,
        )

        if self.persist_path:
            self.save_state()
