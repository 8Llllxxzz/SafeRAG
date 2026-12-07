"""
SafeRAG - Multi-Layer Defense Module

Four-layer defense architecture:
  Layer 1: Input safety detection (pre-inference)
  Layer 2: Retrieval safety filtering (retrieval-stage)
  Layer 3: In-generation monitoring (generation-stage)
  Layer 4: Output filtering (post-generation)
"""

from .circuit_breaker import CircuitBreaker, BreakerState, Violation
from .classifier import (
    SGDClassifier,
    BERTSafetyClassifier,
    BaseSafetyClassifier,
    ClassifyResult,
    create_classifier,
)
from .layer1_input import InputDefenseLayer, RuleEngine, PerplexityDetector, Layer1Result
from .layer2_retrieval import RetrievalDefenseLayer, UnsafeContentFilter, ContentSanitizer, Layer2Result
from .layer3_generation import GenerationMonitor, LogitMonitor, MonitorState
from .layer4_output import OutputDefenseLayer, PatternScanner, ConsistencyChecker, Layer4Result
