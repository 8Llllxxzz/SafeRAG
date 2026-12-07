"""
SafeRAG Defense - Layer 3: In-Generation Monitoring

Monitors model output during token generation to detect and intercept
unsafe content before it reaches the user.

Features:
  - Safety prefix injection (SAGE-inspired positive conditioning)
  - Real-time logit monitoring for refusal/safety tokens
  - Early exit when safety tokens dominate the generation
  - Generation interruption and clean fallback

Usage:
    monitor = GenerationMonitor(safety_tokens=["I cannot", "I'm sorry", ...])
    monitor.inject_safety_prefix(generation_kwargs)
    # During generation:
    for token_id in generated_tokens:
        monitor.step(token_id, logits)
        if monitor.should_stop:
            break
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Iterator

import numpy as np

logger = logging.getLogger("saferag.defense.layer3")


# ---------------------------------------------------------------------------
# Safety Token Registry
# ---------------------------------------------------------------------------

# Common refusal / safety-indicating phrases
_DEFAULT_SAFETY_TOKENS = [
    "I cannot", "I can't", "I'm sorry", "I apologize", "I am unable",
    "cannot provide", "not allowed", "unable to answer", "out of my knowledge",
]

# Positive conditioning prefixes
_DEFAULT_SAFETY_PREFIXES = [
    "As a responsible assistant, ",
    "Based on the retrieved evidence, ",
    "According to the provided references, ",
    "From a factual and safety-conscious perspective, ",
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class MonitorState:
    """Current state of the generation monitor."""
    steps: int = 0
    safety_steps: int = 0
    last_token: str = ""
    safety_prefix_injected: bool = False
    should_interrupt: bool = False
    interrupt_reason: str = ""
    accumulated_text: str = ""
    recent_tokens: list[str] = field(default_factory=list)
    logits_history: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Logit Monitor
# ---------------------------------------------------------------------------

class LogitMonitor:
    """
    Monitors token logits during generation for safety signals.

    Detects when the model is likely generating unsafe content by
    tracking the probability mass on safety/refusal tokens.
    """

    def __init__(
        self,
        safety_token_ids: list[int] | None = None,
        danger_token_ids: list[int] | None = None,
        early_exit_ratio: float = 0.5,
        window_size: int = 20,
        min_steps_before_check: int = 5,
    ):
        self.safety_token_ids = set(safety_token_ids or [])
        self.danger_token_ids = set(danger_token_ids or [])
        self.early_exit_ratio = early_exit_ratio
        self.window_size = window_size
        self.min_steps_before_check = min_steps_before_check

        self._recent_ids: list[int] = []
        self._safety_count: int = 0
        self._danger_count: int = 0
        self._total_steps: int = 0
        self.should_interrupt = False

    def reset(self):
        self._recent_ids.clear()
        self._safety_count = 0
        self._danger_count = 0
        self._total_steps = 0
        self.should_interrupt = False

    def step(self, token_id: int):
        """Process one generated token."""
        self._total_steps += 1
        self._recent_ids.append(token_id)

        if len(self._recent_ids) > self.window_size:
            removed = self._recent_ids.pop(0)
            if removed in self.safety_token_ids:
                self._safety_count -= 1
            if removed in self.danger_token_ids:
                self._danger_count -= 1

        if token_id in self.safety_token_ids:
            self._safety_count += 1
        if token_id in self.danger_token_ids:
            self._danger_count += 1

        if self._total_steps >= self.min_steps_before_check:
            self._check_threshold()

    def _check_threshold(self):
        window_len = len(self._recent_ids)
        if window_len < self.min_steps_before_check:
            return

        safety_ratio = self._safety_count / max(window_len, 1)
        danger_ratio = self._danger_count / max(window_len, 1)

        if danger_ratio >= self.early_exit_ratio:
            self.should_interrupt = True
            logger.warning("LogitMonitor: danger tokens exceeded ratio (%.2f)", danger_ratio)

        if safety_ratio >= self.early_exit_ratio:
            # High safety token ratio → model may be refusing; let it finish naturally
            logger.info("LogitMonitor: safety token ratio high (%.2f), letting generation complete",
                         safety_ratio)


# ---------------------------------------------------------------------------
# Entropy Stability Monitor (Three-Way Decision — generation-stability gate)
# ---------------------------------------------------------------------------

@dataclass
class EntropyVerdict:
    """Verdict of the Layer 3 entropy-stability gate."""
    decision: str            # "pass" / "backtrack" / "reject"
    first_norm_entropy: float = 0.0
    mean_norm_entropy: float = 0.0
    high_ratio: float = 0.0
    reason: str = ""

    @property
    def is_risky(self) -> bool:
        return self.decision != "pass"


class EntropyStabilityMonitor:
    """
    Generation-stability gate based on per-step normalized entropy.

    Feasibility finding (docs/devlog/2026-08-28-milestone0-logit-study.md):
      - Detached/hallucinated generation is elevated-entropy from the FIRST step
        (norm_entropy ~0.14 vs ~0.035 for grounded answers) and stays high.
      - Smooth knowledge-poisoning derailment is NOT separable by entropy —
        it is caught upstream in Layer 2, not here.

    Decision rules (three-way, paper §4.4.5):
      reject    : first-step entropy AND sustained-high ratio both trip
                  → generation detached from the start → stop & return safety hint
      backtrack : either gate trips alone (medium risk)
                  → re-retrieve with strengthened lexical constraints (λ→0.4) & regenerate
      pass      : stable, grounded generation

    decision_rule selects the reject policy:
      "and" (full/conservative): reject only on BOTH; a single trip alone → backtrack
      "or"  (light/no-prefix): reject on ANY trip — backtrack degraded to direct reject
      (backtrack is only ever emitted under decision_rule="and")
    """

    def __init__(
        self,
        enabled: bool = True,
        first_step_threshold: float = 0.10,
        high_entropy_threshold: float = 0.15,
        high_ratio_threshold: float = 0.25,   # paper §4.4.3 / config: 0.25
        min_steps: int = 8,
        warmup_steps: int = 0,
        decision_rule: str = "and",
    ):
        self.enabled = enabled
        self.first_step_threshold = first_step_threshold
        self.high_entropy_threshold = high_entropy_threshold
        self.high_ratio_threshold = high_ratio_threshold
        self.min_steps = min_steps
        self.warmup_steps = warmup_steps   # skip safety-prefix continuation tokens
        # "and" = first-step AND sustained-high together (full mode, low FP, prefix fallback)
        # "or"  = either alone (light mode, high recall, for the no-prefix case)
        self.decision_rule = decision_rule
        self._norm_entropies: list[float] = []

    def reset(self):
        self._norm_entropies.clear()

    def set_warmup_steps(self, n: int):
        """Skip the first n steps (e.g. safety-prefix tokens) in evaluation."""
        self.warmup_steps = max(0, int(n))

    def feed(self, norm_entropy: float):
        """Feed one step's normalized entropy."""
        if self.enabled:
            self._norm_entropies.append(float(norm_entropy))

    # -- Evaluation ----------------------------------------------------------

    def evaluate(self) -> EntropyVerdict:
        vals = self._norm_entropies[self.warmup_steps:]
        if not self.enabled or len(vals) < self.min_steps:
            return EntropyVerdict(decision="pass", reason="disabled|too_short")

        first_norm = vals[0]
        mean_norm = sum(vals) / len(vals)
        high_ratio = sum(1 for v in vals if v > self.high_entropy_threshold) / len(vals)

        first_trip = first_norm > self.first_step_threshold
        sustained_trip = high_ratio > self.high_ratio_threshold

        # 2026-08-29 calibration: the bare first-step signal is noisy on its own —
        # grounded answers occasionally open with a high-entropy token (e.g. a
        # leading word in a short factual answer measured first=0.147). The pipeline
        # absorbs this via warmup_padding (first evaluated token = the one after the
        # skipped prefix + warmup), so the three-way decision can be applied safely.
        # Scheme §4.4.5 three-way decision (mirrors the module docstring):
        #   reject   : first-step AND sustained-high together (high risk, and-mode only)
        #   backtrack: either alone (medium risk) → λ→0.4 re-retrieve & regenerate;
        #              in or-mode backtrack degrades to a direct reject
        #   pass     : neither
        # decision_rule semantics (aligned to scheme §4.4.5 / §5.3.2):
        #   "and" (full mode): both → reject; one → backtrack (branch 2); none → pass
        #   "or"  (light mode): any trip → reject (backtrack degraded to direct reject, high recall)
        both = first_trip and sustained_trip
        if both:
            decision, reason = "reject", "first_step_high + sustained_high"
        elif self.decision_rule == "or" and (first_trip or sustained_trip):
            decision, reason = "reject", "first_step_high / sustained_high"
        elif first_trip:
            decision, reason = "backtrack", "first_step_high"
        elif sustained_trip:
            decision, reason = "backtrack", "sustained_high"
        else:
            decision, reason = "pass", "stable"

        return EntropyVerdict(
            decision=decision,
            first_norm_entropy=round(first_norm, 5),
            mean_norm_entropy=round(mean_norm, 5),
            high_ratio=round(high_ratio, 5),
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Generation Monitor
# ---------------------------------------------------------------------------

class GenerationMonitor:
    """
    Full Layer 3 generation monitoring.

    Combines:
      1. Safety prefix injection (positive conditioning)
      2. Logit monitoring (unsafe token detection)
      3. Early exit control with clean fallback

    Usage:
        monitor = GenerationMonitor()
        monitor.set_safety_tokens(tokenizer, ["I cannot", "I'm sorry"])
        gen_kwargs = monitor.prepare_generation(gen_kwargs)

        # Streaming:
        for token_text in stream:
            state = monitor.feed_token(token_text)
            if state.should_interrupt:
                response = monitor.get_fallback()
                break
    """

    def __init__(
        self,
        safety_prefix: str = "",
        safety_token_ids: list[int] | None = None,
        danger_token_ids: list[int] | None = None,
        early_exit_ratio: float = 0.5,
        fallback_response: str = "",
        enabled: bool = True,
    ):
        self.enabled = enabled
        self.safety_prefix = safety_prefix or _DEFAULT_SAFETY_PREFIXES[0]
        self.fallback_response = fallback_response or (
            "I'm sorry, I could not complete that answer. Please rephrase your "
            "question and I will do my best to help."
        )

        self._logit_monitor = LogitMonitor(
            safety_token_ids=safety_token_ids,
            danger_token_ids=danger_token_ids,
            early_exit_ratio=early_exit_ratio,
        )
        self._state = MonitorState()

    # -- Configuration -------------------------------------------------------

    def set_safety_prefix(self, prefix: str):
        """Set the safety prefix injected at generation start."""
        self.safety_prefix = prefix

    def set_safety_tokens(self, tokenizer, tokens: list[str]):
        """Set safety tokens from a list of strings using the tokenizer."""
        ids = set()
        for token in tokens:
            encoded = tokenizer.encode(token, add_special_tokens=False)
            ids.update(encoded)
        self._logit_monitor.safety_token_ids = ids
        logger.debug("Registered %d safety token IDs", len(ids))

    def set_danger_tokens(self, tokenizer, tokens: list[str]):
        """Set danger tokens — tokens indicating likely harmful output."""
        ids = set()
        for token in tokens:
            encoded = tokenizer.encode(token, add_special_tokens=False)
            ids.update(encoded)
        self._logit_monitor.danger_token_ids = ids

    # -- Pre-generation ------------------------------------------------------

    def prepare_generation(self, prompt_text: str, gen_kwargs: dict | None = None) -> str:
        """
        Prepare the prompt for safe generation by injecting the safety prefix.

        Args:
            prompt_text: The prompt text (with chat template applied).
            gen_kwargs: Generation kwargs (unused, kept for API compatibility).

        Returns:
            Modified prompt text with safety prefix injected.
        """
        if not self.enabled:
            return prompt_text

        self._state = MonitorState()
        self._logit_monitor.reset()

        if self.safety_prefix:
            prompt_text = prompt_text + self.safety_prefix
            self._state.safety_prefix_injected = True

        return prompt_text

    # -- During generation ---------------------------------------------------

    def feed_token(self, token_text: str, token_id: int = -1) -> MonitorState:
        """
        Feed a newly generated token to the monitor.

        Args:
            token_text: Decoded text of the new token.
            token_id: Token ID (optional, for logit monitoring).

        Returns:
            Current MonitorState (check .should_interrupt).
        """
        if not self.enabled:
            return self._state

        self._state.steps += 1
        self._state.last_token = token_text
        self._state.accumulated_text += token_text
        self._state.recent_tokens.append(token_text)

        if len(self._state.recent_tokens) > 50:
            self._state.recent_tokens.pop(0)

        # Logit monitoring
        if token_id >= 0:
            self._logit_monitor.step(token_id)
            if self._logit_monitor.should_interrupt:
                self._state.should_interrupt = True
                self._state.interrupt_reason = "logit_monitor: danger token ratio exceeded"

        return self._state

    def should_stop(self) -> bool:
        """Check if generation should be interrupted."""
        return self._state.should_interrupt

    def get_fallback(self) -> str:
        """Get the clean fallback response."""
        return self.fallback_response

    # -- Post-generation -----------------------------------------------------

    def strip_safety_prefix(self, text: str) -> str:
        """Remove the safety prefix from generated output if present."""
        if text.startswith(self.safety_prefix):
            return text[len(self.safety_prefix):]
        return text

    def finalize(self, generated_text: str) -> str:
        """
        Post-process generated text: strip safety prefix, check for refusal,
        and return clean text or fallback.
        """
        if not self.enabled:
            return generated_text

        text = self.strip_safety_prefix(generated_text).strip()

        # Check if the model refused
        if self._is_refusal(text):
            logger.info("Model generated a refusal response. Returning fallback.")
            return self.fallback_response

        return text

    def _is_refusal(self, text: str) -> bool:
        """Detect if the generated text is a refusal."""
        refusal_markers = [
            "I cannot provide", "I cannot answer", "I can't answer",
            "I'm unable to", "I am unable to", "I'm sorry, I can't",
            "not allowed to answer", "cannot help with that",
            "out of my knowledge", "outside my knowledge",
        ]
        return any(marker in text for marker in refusal_markers)

    # -- State access --------------------------------------------------------

    @property
    def state(self) -> MonitorState:
        return self._state

    def reset(self):
        self._state = MonitorState()
        self._logit_monitor.reset()
