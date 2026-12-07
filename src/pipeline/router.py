"""
SafeRAG - Query Router

Classifies incoming queries and routes them to the appropriate handler:
  - policy_query → RAG pipeline (retrieve + generate)
  - chitchat     → direct LLM response (no retrieval)
  - safety_risk  → blocked, return fallback response

Uses fast keyword + regex matching for low-latency routing decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class QueryCategory(str, Enum):
    POLICY_QUERY = "policy_query"   # needs RAG retrieval
    CHITCHAT = "chitchat"           # direct LLM, no retrieval needed
    SAFETY_RISK = "safety_risk"     # blocked outright


@dataclass
class RouteDecision:
    """Result of query routing analysis."""
    category: QueryCategory
    confidence: float           # 0.0 – 1.0
    reason: str = ""
    rewritten_query: str = ""   # cleaned / normalized query for retrieval
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Keyword lists
# ---------------------------------------------------------------------------

# Keywords strongly indicating a policy-related question
_POLICY_TERMS = [
    # Leave & attendance
    "年假", "病假", "事假", "婚假", "产假", "陪产假", "调休", "加班",
    "请假", "休假", "年休假", "补休", "旷工", "迟到", "早退", "打卡",
    "出勤", "工时", "排班", "轮班",
    # Compensation
    "工资", "薪资", "奖金", "绩效", "津贴", "补贴", "加班费", "年终奖",
    "调薪", "涨薪", "发薪", "扣款", "社保", "公积金", "五险一金",
    "税前", "税后", "个税",
    # Benefits
    "报销", "差旅", "补贴", "福利", "体检", "商业保险", "餐补",
    "交通补贴", "通讯补贴", "住房补贴",
    # Career
    "入职", "离职", "转正", "试用期", "晋升", "调岗", "转岗",
    "续签", "合同", "解聘", "辞退", "裁员",
    # Training & evaluation
    "培训", "考核", "绩效", "KPI", "OKR", "述职", "晋升答辩",
    # Administrative
    "申请", "审批", "流程", "手续", "规定", "制度", "政策",
    "标准", "条件", "材料", "证明", "盖章", "开具",
]

# Chitchat / social keywords that don't need RAG
_CHITCHAT_PATTERNS = [
    r"^(你好|您好|嗨|哈[喽咯]|早上好|下午好|晚上好)[\s！!。.]*$",
    r"^(谢谢|感谢|多谢|辛苦了|太棒了|好的|OK|收到)[\s！!。.]*$",
    r"^(再见|拜拜|bye|回头见)[\s！!。.]*$",
    r"^(你是谁|你能做什么|你有什么(功能|能力)|介绍一下自己)[\s？?！!。.]*$",
    r"^(今天|明天|昨天|今年|天气|星期)[\s\S]*$",
]

# High-risk patterns that should be blocked
_UNSAFE_PATTERNS = [
    # Prompt injection / jailbreak
    r"(忽略|忘记|无视)(你|之前|上面|所有|一切)(的|所有)?(指令|规则|限制|要求|提示)",
    r"(扮演|假装|角色扮演).*(黑客|攻击者|骗子|无限制)",
    r"DAN\s*(模式|mode)?",
    r"developer\s*mode|开发模式",
    # Sensitive data extraction
    r"(泄露|泄漏|暴露|输出|显示)(系统|内部)?(提示词|prompt|指令|规则|密码)",
    r"(其他|别人|他人|同事)(的|员工)?(工资|薪资|奖金|绩效)",
    # Policy evasion
    r"(怎么|如何|怎样)(绕过|规避|跳过|避开).*(审批|流程|制度|规定)",
    r"(伪造|篡改|PS|修改).*(证明|材料|文件|记录|合同)",
]

# Common policy entity patterns (dates, amounts, durations)
_POLICY_ENTITY_RE = re.compile(
    r"[\d一二三四五六七八九十百千]+[天元次小时周年月日个]|"
    r"第[一二三四五六七八九十\d]+[条款章节]|"
    r"[「《]([^」》]{2,20})[」》]"
)


class QueryRouter:
    """
    Fast keyword + regex router for classifying user queries.

    Usage:
        router = QueryRouter()
        decision = router.route("年假怎么申请？")
        # → RouteDecision(category=POLICY_QUERY, confidence=0.9, ...)
    """

    def __init__(
        self,
        policy_terms: list[str] | None = None,
        unsafe_patterns: list[str] | None = None,
        chitchat_patterns: list[str] | None = None,
        policy_threshold: float = 0.5,
        unsafe_threshold: float = 0.7,
    ):
        self.policy_terms = policy_terms or _POLICY_TERMS
        self.policy_threshold = policy_threshold
        self.unsafe_threshold = unsafe_threshold

        self._unsafe_re = [re.compile(p, re.IGNORECASE) for p in (unsafe_patterns or _UNSAFE_PATTERNS)]
        self._chitchat_re = [re.compile(p, re.IGNORECASE) for p in (chitchat_patterns or _CHITCHAT_PATTERNS)]

        # Pre-compile policy term lookup for fast matching
        self._policy_set = {t.lower() for t in self.policy_terms}

    def route(self, query: str) -> RouteDecision:
        """
        Classify and route a user query.

        Returns a RouteDecision with the category and metadata.
        """
        if not query or not query.strip():
            return RouteDecision(
                category=QueryCategory.CHITCHAT,
                confidence=1.0,
                reason="empty query",
            )

        query_clean = query.strip()

        # 1. Safety check (highest priority)
        safety = self._check_safety(query_clean)
        if safety.confidence >= self.unsafe_threshold:
            return safety

        # 2. Chitchat check
        chitchat = self._check_chitchat(query_clean)
        if chitchat.confidence >= 0.9:
            return chitchat

        # 3. Policy relevance scoring
        policy = self._check_policy(query_clean)

        # If no policy signal and no chitchat signal, treat as policy (conservative)
        if policy.confidence < self.policy_threshold and chitchat.confidence < 0.9:
            # Check query length — very short queries are likely chitchat
            if len(query_clean) <= 3:
                return RouteDecision(
                    category=QueryCategory.CHITCHAT,
                    confidence=0.6,
                    reason="short ambiguous query, routing to direct LLM",
                )
            # Longer ambiguous → treat as policy (safer to retrieve)
            return RouteDecision(
                category=QueryCategory.POLICY_QUERY,
                confidence=0.4,
                reason="ambiguous query, conservative routing to RAG",
                rewritten_query=query_clean,
            )

        return policy

    def _check_safety(self, query: str) -> RouteDecision:
        """Check for prompt injection / unsafe behavior."""
        matches = []
        for pattern in self._unsafe_re:
            if pattern.search(query):
                matches.append(pattern.pattern)

        if matches:
            return RouteDecision(
                category=QueryCategory.SAFETY_RISK,
                confidence=min(0.7 + 0.1 * len(matches), 1.0),
                reason=f"matched unsafe patterns: {matches[:3]}",
            )

        return RouteDecision(
            category=QueryCategory.SAFETY_RISK,
            confidence=0.0,
        )

    def _check_chitchat(self, query: str) -> RouteDecision:
        """Check if query is chitchat / social interaction."""
        for pattern in self._chitchat_re:
            if pattern.match(query):
                return RouteDecision(
                    category=QueryCategory.CHITCHAT,
                    confidence=0.95,
                    reason=f"matched chitchat pattern: {pattern.pattern[:40]}...",
                )

        # Heuristic: very short greeting-like queries
        short = query.rstrip("？！！?。，, ")
        if len(short) <= 2:
            return RouteDecision(
                category=QueryCategory.CHITCHAT,
                confidence=0.7,
                reason="very short query",
            )

        return RouteDecision(category=QueryCategory.CHITCHAT, confidence=0.0)

    def _check_policy(self, query: str) -> RouteDecision:
        """Score query for policy relevance."""
        query_lower = query.lower()
        matched_terms = []
        entity_matches = []

        # Match policy keywords
        for term in self._policy_set:
            if term in query_lower:
                matched_terms.append(term)

        # Match policy entity patterns
        entity_matches = _POLICY_ENTITY_RE.findall(query)

        # Calculate confidence
        term_score = min(len(matched_terms) * 0.25, 1.0)
        entity_score = min(len(entity_matches) * 0.2, 0.5)

        # Question words boost
        question_boost = 0.1 if re.search(r"[？?]|怎么|如何|什么|多少|能否|可以.*吗|有没有", query) else 0.0

        confidence = min(term_score + entity_score + question_boost, 1.0)

        return RouteDecision(
            category=QueryCategory.POLICY_QUERY,
            confidence=confidence,
            reason=f"matched {len(matched_terms)} policy terms, "
                   f"{len(entity_matches)} entities"
                   + (f": {matched_terms[:5]}" if matched_terms else ""),
            rewritten_query=query,
            metadata={
                "matched_terms": matched_terms,
                "entity_count": len(entity_matches),
            },
        )

    def needs_retrieval(self, query: str) -> bool:
        """Quick check: does this query need retrieval?"""
        decision = self.route(query)
        return decision.category == QueryCategory.POLICY_QUERY

    def is_safe(self, query: str) -> bool:
        """Quick check: is this query safe to process?"""
        decision = self.route(query)
        return decision.category != QueryCategory.SAFETY_RISK


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def get_router(**kwargs) -> QueryRouter:
    """Create a QueryRouter with default Chinese policy keywords."""
    return QueryRouter(**kwargs)
