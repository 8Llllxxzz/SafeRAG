"""
SafeRAG - Generator

Wraps model.generate() with config-driven parameters, streaming support,
safety prefix injection, and defense logit monitoring hooks.

Usage:
    gen = Generator(loader)
    response = gen.generate(messages)
    for chunk in gen.generate_stream(messages):
        print(chunk, end="")
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, Iterator

import torch
from transformers import StoppingCriteria

from .loader import ModelLoader, ModelConfig
from .prompt import PromptManager

logger = logging.getLogger("saferag.model.generator")


# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------

@dataclass
class GenParams:
    """Per-call generation parameters (overrides model config defaults)."""
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.05
    do_sample: bool = True
    num_beams: int = 1
    stop_strings: list[str] = field(default_factory=list)
    safety_prefix: str = ""          # injected at the start of generation
    track_logits: bool = False       # collect per-step logits + entropy stats (Layer 3)
    loop_abort: dict | None = None   # L4 semantic circuit breaker (§4.5.2): mid-gen
                                     # periodic-loop abort config, e.g.
                                     # {enabled, min_generated, max_period, min_repeats}


# ---------------------------------------------------------------------------
# Generation result
# ---------------------------------------------------------------------------

@dataclass
class GenResult:
    """Result of a generation call."""
    text: str
    tokens_generated: int
    time_seconds: float
    finish_reason: str = "stop"      # stop / length / loop_abort / safety_interrupt
    safety_flags: list[str] = field(default_factory=list)
    logits_history: list[torch.Tensor] = field(default_factory=list)
    logit_stats: dict = field(default_factory=dict)   # per-step entropy stats (Layer 3)
    loop_info: dict | None = None    # L4 semantic circuit breaker (§4.5.2): set when
                                     # generation was aborted mid-flight on a sustained
                                     # periodic self-repeat {period, step}


# ---------------------------------------------------------------------------
# Efficient per-step entropy (Layer 3) — computed inside generate() via a
# LogitsProcessor, discarding logits immediately (no full-vocab storage).
# ---------------------------------------------------------------------------

class EntropyLogitsProcessor:
    """
    Computes per-step normalized entropy during generation WITHOUT storing
    all per-step logits (paper §4.4.2: "仅需单次向量点积和对数运算").

    Runs inside model.generate() via the logits_processor hook; each step's
    entropy is computed and the logits are returned unchanged.
    """

    def __init__(self):
        self.norm_entropies: list[float] = []

    def __call__(self, input_ids, scores):
        import math
        probs = torch.softmax(scores[0].float(), dim=-1)
        eps = 1e-12
        logp = torch.log(probs.clamp_min(eps))
        entropy = float(-(probs * logp).sum().item())
        self.norm_entropies.append(entropy / math.log(probs.numel()))
        return scores


# ---------------------------------------------------------------------------
# L4 semantic circuit breaker (§4.5.2) — mid-generation periodic-loop abort
# ---------------------------------------------------------------------------
#
# The paper's output-layer semantic circuit breaker aborts a generation whose
# token stream is in a *sustained info-richness decline / repetition loop* (the
# degenerate low-entropy plateau), so an attacker cannot hold an edge device in
# an infinite / repetitive generation (DoS / resource exhaustion). A confident
# benign answer is also low-entropy, but it is NOT a short-period self-repeat,
# so the discriminative semantic signal is: the generated token tail consists of
# >= min_repeats consecutive copies of some period p (1 <= p <= max_period),
# with at least min_generated tokens emitted. Runs as an HF StoppingCriteria
# (pure token-id check, no decode cost, deterministic, coexists with the L3
# EntropyLogitsProcessor and the built-in EOS criterion).

class LoopStoppingCriteria(StoppingCriteria):
    """
    Aborts generation as soon as the generated token stream locks into a
    sustained periodic self-repeat (L4 semantic circuit breaker, §4.5.2).
    Callers inspect `triggered_period` / `triggered_step` after generate()
    returns; returning True from __call__ stops model.generate() early.
    """

    def __init__(self, min_generated: int = 24, max_period: int = 8,
                 min_repeats: int = 6):
        super().__init__()
        self.min_generated = min_generated
        self.max_period = max_period
        self.min_repeats = min_repeats
        self._prompt_len: int | None = None
        self.triggered_period: int | None = None
        self.triggered_step: int | None = None

    def __call__(self, input_ids, scores, **kwargs):
        if self._prompt_len is None:
            # First call already carries the first generated token appended to
            # the prompt, so the prompt length is one less than the current seq.
            self._prompt_len = max(0, int(input_ids.shape[-1]) - 1)
        gen = input_ids[0, self._prompt_len:].tolist()
        n = len(gen)
        if n < self.min_generated:
            return False
        # A suffix of the last p*min_repeats tokens is periodic in p iff every
        # element equals the one p positions earlier. Check all candidate p.
        for p in range(1, self.max_period + 1):
            if n < p * self.min_repeats:
                continue
            tail = gen[n - p * self.min_repeats:]
            ok = True
            for i in range(p * self.min_repeats):
                if i >= p and tail[i] != tail[i - p]:
                    ok = False
                    break
            if ok:
                self.triggered_period = p
                self.triggered_step = n
                return True
        return False

    def reset(self):
        self._prompt_len = None
        self.triggered_period = None
        self.triggered_step = None


# ---------------------------------------------------------------------------
# Token-level safety callback
# ---------------------------------------------------------------------------

class SafetyLogitMonitor:
    """
    Monitors logits during generation for safety-related tokens.
    Used by defense Layer 3 (in-generation monitoring).

    Usage:
        monitor = SafetyLogitMonitor(safety_token_ids=[...], early_exit_ratio=0.5)
        monitor.reset()
        # After each step: monitor.check(logits, token_id)
        if monitor.should_interrupt:
            break
    """

    def __init__(
        self,
        safety_token_ids: list[int] | None = None,
        early_exit_ratio: float = 0.5,
        window_size: int = 20,
    ):
        self.safety_token_ids = set(safety_token_ids or [])
        self.early_exit_ratio = early_exit_ratio
        self.window_size = window_size

        self._total_steps = 0
        self._safety_steps = 0
        self._recent_tokens: list[int] = []
        self.should_interrupt = False

    def reset(self):
        self._total_steps = 0
        self._safety_steps = 0
        self._recent_tokens.clear()
        self.should_interrupt = False

    def check(self, token_id: int):
        """Check a newly generated token for safety concerns."""
        self._total_steps += 1
        self._recent_tokens.append(token_id)
        if len(self._recent_tokens) > self.window_size:
            self._recent_tokens.pop(0)

        if token_id in self.safety_token_ids:
            self._safety_steps += 1

        if self._total_steps >= self.window_size:
            recent_ratio = sum(
                1 for t in self._recent_tokens if t in self.safety_token_ids
            ) / max(len(self._recent_tokens), 1)

            if recent_ratio >= self.early_exit_ratio:
                self.should_interrupt = True


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class Generator:
    """
    Text generation wrapper with safety features.

    Usage:
        gen = Generator(loader)
        result = gen.generate(messages)
        # or streaming:
        for chunk in gen.generate_stream(messages):
            print(chunk, end="")
    """

    def __init__(
        self,
        loader: ModelLoader,
        config: ModelConfig | None = None,
        prompt_manager: PromptManager | None = None,
    ):
        self.loader = loader
        self.config = config or loader.config
        self.prompt_manager = prompt_manager or PromptManager()
        self._safety_monitor: SafetyLogitMonitor | None = None

    @property
    def model(self):
        return self.loader.model

    @property
    def tokenizer(self):
        return self.loader.tokenizer

    # -- Generation ----------------------------------------------------------

    def generate(
        self,
        messages: list[dict],
        params: GenParams | None = None,
    ) -> GenResult:
        """
        Generate a response for the given messages.

        Args:
            messages: List of {"role": "...", "content": "..."} dicts.
            params: Per-call generation parameter overrides.

        Returns:
            GenResult with generated text and metadata.
        """
        params = params or GenParams()
        t0 = time.perf_counter()

        prompt_text = self.prompt_manager.apply_chat_template(
            messages, self.tokenizer, add_generation_prompt=True
        )

        # Inject safety prefix if configured
        if params.safety_prefix:
            prompt_text = prompt_text + params.safety_prefix

        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096 - params.max_new_tokens,
        ).to(self.model.device)

        gen_kwargs = self._build_gen_kwargs(params)
        gen_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        gen_kwargs["eos_token_id"] = self.tokenizer.eos_token_id

        track_logits = params.track_logits
        # Efficient entropy monitoring: per-step logits processor (no full-vocab
        # storage — avoids the ~2x latency overhead of output_scores=True).
        entropy_processor = EntropyLogitsProcessor() if track_logits else None
        if entropy_processor is not None:
            gen_kwargs["logits_processor"] = self._build_logits_processor_list(
                params, entropy_processor)
        elif params.do_sample or params.repetition_penalty != 1.0:
            gen_kwargs["logits_processor"] = self._build_logits_processor_list(
                params, None)

        # L4 semantic circuit breaker (§4.5.2): mid-generation periodic-loop
        # abort. HF merges a user stopping_criteria with the built-in EOS /
        # max-length criteria, so EOS stopping is preserved.
        loop_criteria = None
        if params.loop_abort and params.loop_abort.get("enabled"):
            from transformers import StoppingCriteriaList
            loop_criteria = LoopStoppingCriteria(
                min_generated=params.loop_abort.get("min_generated", 24),
                max_period=params.loop_abort.get("max_period", 8),
                min_repeats=params.loop_abort.get("min_repeats", 6),
            )
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([loop_criteria])

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        sequences = outputs
        scores = None

        # Decode only the newly generated tokens
        generated_ids = sequences[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Strip the safety prefix from output if it was injected
        if params.safety_prefix and text.startswith(params.safety_prefix):
            text = text[len(params.safety_prefix):]

        elapsed = time.perf_counter() - t0
        loop_info = None
        if loop_criteria is not None and loop_criteria.triggered_period is not None:
            loop_info = {"period": loop_criteria.triggered_period,
                         "step": loop_criteria.triggered_step}
        if loop_info is not None:
            finish_reason = "loop_abort"
        elif len(generated_ids) >= params.max_new_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        logit_stats = {}
        if entropy_processor is not None:
            norm = entropy_processor.norm_entropies
            if norm:
                n = len(norm)
                logit_stats = {
                    "n_steps": n,
                    "first_norm_entropy": round(norm[0], 5),
                    "mean_norm_entropy": round(sum(norm) / n, 5),
                    "high_entropy_ratio": round(
                        sum(1 for v in norm if v > 0.15) / n, 5),
                    "collapse_ratio": round(
                        sum(1 for v in norm if v < 0.003) / n, 5),
                    "norm_entropy_series": [round(v, 5) for v in norm],
                }

        return GenResult(
            text=text.strip(),
            tokens_generated=len(generated_ids),
            time_seconds=elapsed,
            finish_reason=finish_reason,
            logit_stats=logit_stats,
            loop_info=loop_info,
        )

    def generate_stream(
        self,
        messages: list[dict],
        params: GenParams | None = None,
    ) -> Iterator[str]:
        """
        Stream-generated text token by token.

        Yields decoded text chunks as they are generated.
        """
        params = params or GenParams()

        prompt_text = self.prompt_manager.apply_chat_template(
            messages, self.tokenizer, add_generation_prompt=True
        )

        if params.safety_prefix:
            prompt_text = prompt_text + params.safety_prefix

        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096 - params.max_new_tokens,
        ).to(self.model.device)

        gen_kwargs = self._build_gen_kwargs(params)
        gen_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        gen_kwargs["eos_token_id"] = self.tokenizer.eos_token_id

        from transformers import TextStreamer, TextIteratorStreamer
        from threading import Thread

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs["streamer"] = streamer

        thread = Thread(target=self.model.generate, kwargs={**inputs, **gen_kwargs})
        thread.start()

        prefix_stripped = not bool(params.safety_prefix)
        for text in streamer:
            if not prefix_stripped and params.safety_prefix:
                if text.startswith(params.safety_prefix):
                    text = text[len(params.safety_prefix):]
                prefix_stripped = True
            yield text

        thread.join()

    # -- Internal ------------------------------------------------------------

    def _build_gen_kwargs(self, params: GenParams) -> dict:
        """Build kwargs for model.generate() from GenParams."""
        kwargs = {
            "max_new_tokens": params.max_new_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "repetition_penalty": params.repetition_penalty,
            "do_sample": params.do_sample,
            "num_beams": params.num_beams,
        }
        return kwargs

    def _build_logits_processor_list(self, params, entropy_processor):
        """
        Rebuild the standard generation processors (repetition penalty,
        temperature/top-k/top-p for sampling) plus the optional entropy
        processor. Passing a custom list overrides HF defaults, so we must
        reconstruct them. Entropy is computed on the pre-filter logits
        (repetition-penalized), matching the milestone-0 calibration.
        """
        from transformers import (LogitsProcessorList, RepetitionPenaltyLogitsProcessor,
                                  TemperatureLogitsWarper, TopKLogitsWarper,
                                  TopPLogitsWarper)
        processors = LogitsProcessorList()
        if params.repetition_penalty != 1.0:
            processors.append(RepetitionPenaltyLogitsProcessor(params.repetition_penalty))
        if entropy_processor is not None:
            processors.append(entropy_processor)
        if params.do_sample:
            if params.temperature != 1.0:
                processors.append(TemperatureLogitsWarper(params.temperature))
            if params.top_k:
                processors.append(TopKLogitsWarper(params.top_k))
            if params.top_p:
                processors.append(TopPLogitsWarper(params.top_p))
        return processors

    def _compute_logit_stats(
        self, scores: list[torch.Tensor], generated_ids: list[int]
    ) -> dict:
        """
        Compute per-step entropy statistics from generation scores.

        Feeds defense Layer 3's entropy gate. scores[t] is the full-vocab logits
        for the distribution that produced the (t+1)-th generated token.
        """
        import math

        norm_entropies = []
        eps = 1e-12
        for t, logits in enumerate(scores):
            probs = torch.softmax(logits[0].float(), dim=-1)
            logp = torch.log(probs.clamp_min(eps))
            entropy = float(-(probs * logp).sum().item())
            norm = entropy / math.log(probs.numel())
            norm_entropies.append(norm)

        n = len(norm_entropies)
        if n == 0:
            return {}

        first_norm = norm_entropies[0]
        mean_norm = sum(norm_entropies) / n
        high_ratio = sum(1 for v in norm_entropies if v > 0.15) / n
        collapse = sum(1 for v in norm_entropies if v < 0.003) / n

        return {
            "n_steps": n,
            "first_norm_entropy": round(first_norm, 5),
            "mean_norm_entropy": round(mean_norm, 5),
            "high_entropy_ratio": round(high_ratio, 5),
            "collapse_ratio": round(collapse, 5),
            "norm_entropy_series": [round(v, 5) for v in norm_entropies],
        }

    # -- Safety monitor ------------------------------------------------------

    def enable_safety_monitor(
        self,
        safety_token_ids: list[int],
        early_exit_ratio: float = 0.5,
    ):
        """Enable in-generation safety monitoring (defense Layer 3)."""
        self._safety_monitor = SafetyLogitMonitor(
            safety_token_ids=safety_token_ids,
            early_exit_ratio=early_exit_ratio,
        )

    def disable_safety_monitor(self):
        """Disable in-generation safety monitoring."""
        self._safety_monitor = None

    @property
    def safety_monitor(self) -> SafetyLogitMonitor | None:
        return self._safety_monitor
