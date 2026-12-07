"""
SafeRAG - QA Pair Generator

Generates training data for domain fine-tuning from document chunks.
Supports template-based generation and LLM-based synthesis.
"""

import json
import re
import random
from pathlib import Path
from dataclasses import dataclass, field

from .chunker import Chunk


@dataclass
class QAPair:
    """A single question-answer pair or multi-turn conversation."""
    id: str
    messages: list[dict]   # [{"role": "user/assistant", "content": "..."}]
    source_chunks: list[int] = field(default_factory=list)  # chunk IDs used
    category: str = ""     # factual / policy / scenario / edge_case

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "messages": self.messages,
            "source_chunks": self.source_chunks,
            "category": self.category,
        }

    def to_chat_format(self, system_prompt: str = "") -> dict:
        """Convert to OpenAI-compatible chat format."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.extend(self.messages)
        return {"messages": messages}


# ============================================================================
# Template-Based Generation
# ============================================================================

_TEMPLATES = {
    "factual": [
        "{entity}是多少？",
        "{entity}是什么？",
        "{entity}包括哪些？",
        "{entity}有几天？",
        "{entity}的标准是什么？",
        "{entity}的金额是多少？",
        "请问{entity}的具体规定？",
    ],
    "policy": [
        "{entity}怎么申请？",
        "{entity}需要什么条件？",
        "{entity}的流程是什么？",
        "{entity}需要哪些材料？",
        "如果{condition}，可以{entity}吗？",
        "{entity}的期限是多久？",
        "{entity}可以延期吗？",
    ],
    "scenario": [
        "我{condition}，请问可以{entity}吗？",
        "如果{condition}，{entity}怎么处理？",
        "{condition}的情况下，{entity}有什么规定？",
        "我刚入职，{entity}是怎么算的？",
        "准备离职了，{entity}怎么办理？",
    ],
}

_CONDITION_TEMPLATES = [
    "在{period}期间",
    "因为{reason}",
    "遇到{event}",
    "需要{need}",
    "超过{limit}",
]


def generate_from_chunks(
    chunks: list[Chunk],
    num_per_chunk: int = 5,
    categories: list[str] | None = None,
    seed: int = 42,
) -> list[QAPair]:
    """
    Generate QA pairs from chunks using template matching.

    Extracts entities (dates, amounts, policy names) from chunk text and
    fills templates to create diverse QA pairs.

    Args:
        chunks: List of document chunks.
        num_per_chunk: Max number of QA pairs to generate per chunk.
        categories: Subset of categories to use (factual, policy, scenario).
        seed: Random seed for reproducibility.

    Returns:
        List of QAPair objects.
    """
    random.seed(seed)
    if categories is None:
        categories = ["factual", "policy", "scenario"]

    qa_pairs = []
    pair_id = 0

    for chunk in chunks:
        entities = _extract_entities(chunk.text)
        if not entities:
            continue

        # Shuffle to get diversity across chunks
        sampled = random.sample(entities, min(len(entities), num_per_chunk))
        n_per_entity = max(1, num_per_chunk // len(sampled)) if sampled else 0

        for entity_text, entity_type in sampled:
            count = 0
            for cat in categories:
                if count >= n_per_entity:
                    break
                templates = _TEMPLATES.get(cat, _TEMPLATES["factual"])
                template = random.choice(templates)

                question = template.format(entity=entity_text, condition="")
                # Add condition for scenario type
                if cat == "scenario":
                    cond = random.choice(_CONDITION_TEMPLATES).format(
                        period="试用期", reason="生病", event="出差", need="加班", limit="规定时间"
                    )
                    question = template.format(entity=entity_text, condition=cond)

                # Build answer from chunk context
                answer = _build_answer(entity_text, chunk.text)

                qa_pairs.append(QAPair(
                    id=f"tpl_{pair_id:04d}",
                    messages=[
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                    source_chunks=[chunk.id],
                    category=cat,
                ))
                pair_id += 1
                count += 1

    return qa_pairs


def _extract_entities(text: str) -> list[tuple[str, str]]:
    """
    Extract candidate entities for QA generation.
    Returns list of (entity_text, entity_type).
    """
    entities = []

    # Numeric policies: "X天", "X元", "X次", "X小时"
    for match in re.finditer(r"[\d一二三四五六七八九十百]+[天元次小时周年月日]", text):
        entities.append((match.group(), "numeric_policy"))

    # Rule names in quotes or brackets: 「XX」, 《XX》, "XX"
    for match in re.finditer(r"[「《\"]([^」》\"]{2,20})[」》\"]", text):
        entities.append((match.group(1), "policy_name"))

    # Key noun phrases: XXX制度, XXX规定, XXX流程, XXX条件
    for match in re.finditer(r"([一-鿿]{2,10}(?:制度|规定|流程|条件|标准|办法|细则|申请|审批))", text):
        entities.append((match.group(1), "policy_term"))

    # Time-related: X年X月, X个工作日
    for match in re.finditer(r"[\d一二三四五六七八九十]+个?(?:工作日|自然日|日历日|小时)", text):
        entities.append((match.group(), "time_rule"))

    # Deduplicate by entity text
    seen = set()
    unique = []
    for e_text, e_type in entities:
        if e_text not in seen:
            seen.add(e_text)
            unique.append((e_text, e_type))

    return unique


def _build_answer(entity_text: str, chunk_text: str) -> str:
    """Extract the sentence(s) containing the entity as a draft answer."""
    sentences = re.split(r"[。！？\n]", chunk_text)
    relevant = [s.strip() for s in sentences if entity_text in s]
    if relevant:
        return "。".join(relevant[:3]) + "。"
    # Fallback: return the full chunk as context
    return chunk_text[:300]


# ============================================================================
# LLM-Based Synthesis
# ============================================================================

def synthesize_with_llm(
    chunks: list[Chunk],
    num_pairs: int = 500,
    llm_model: str = "local",
    system_prompt: str = "",
    local_model=None,
    local_tokenizer=None,
) -> list[QAPair]:
    """
    Generate QA pairs using an LLM for higher quality and diversity.

    Args:
        chunks: Document chunks to generate questions from.
        num_pairs: Target number of QA pairs to generate.
        llm_model: "local" (use Qwen2.5-3B) or model name for API.
        system_prompt: Optional system prompt for generation context.

    Returns:
        List of QAPair objects.
    """
    synthesis_prompt = """你是一个训练数据生成助手。请基于以下文档内容，生成多样化的问答对。

要求：
1. 问题类型多样化：事实查询、政策解释、场景咨询
2. 答案必须严格基于文档内容，不要编造
3. 每个问答对用以下JSON格式输出：
   {{"question": "...", "answer": "...", "category": "factual|policy|scenario"}}

文档内容：
{chunk_text}

请生成 {n} 个问答对："""

    qa_pairs = []
    pair_id = 0
    chunks_per_batch = min(5, len(chunks))
    pairs_per_chunk = max(1, num_pairs // len(chunks)) if chunks else 0

    for i in range(0, len(chunks), chunks_per_batch):
        batch = chunks[i:i + chunks_per_batch]
        combined_text = "\n\n---\n\n".join(c.text for c in batch)
        n = min(pairs_per_chunk * len(batch), num_pairs - len(qa_pairs))

        prompt = synthesis_prompt.format(chunk_text=combined_text[:3000], n=n)

        if llm_model == "local":
            response = _call_local_llm(prompt, local_model, local_tokenizer)
        else:
            response = _call_api_llm(prompt, llm_model)

        for item in _parse_json_response(response):
            qa_pairs.append(QAPair(
                id=f"syn_{pair_id:04d}",
                messages=[
                    {"role": "user", "content": item["question"]},
                    {"role": "assistant", "content": item["answer"]},
                ],
                source_chunks=[c.id for c in batch],
                category=item.get("category", "factual"),
            ))
            pair_id += 1

            if len(qa_pairs) >= num_pairs:
                break

        if len(qa_pairs) >= num_pairs:
            break

    return qa_pairs


def _call_local_llm(prompt: str, model=None, tokenizer=None) -> str:
    """Call local model for data synthesis. Pass pre-loaded model/tokenizer to reuse."""
    import torch

    _model = model
    _tokenizer = tokenizer

    # Load once if not provided
    if _model is None or _tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_path = "models/Qwen2.5-3B-Instruct"
        _tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        _model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
        )

    messages = [{"role": "user", "content": prompt}]
    text = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)
    outputs = _model.generate(**inputs, max_new_tokens=1024, temperature=0.8, do_sample=True)
    return _tokenizer.decode(outputs[0], skip_special_tokens=True)


def _call_api_llm(prompt: str, model_name: str) -> str:
    """Stub for external API LLM calls (GPT-4o, DeepSeek, etc.)."""
    # Implement based on the specific API (OpenAI, Anthropic, etc.)
    raise NotImplementedError(f"API LLM '{model_name}' not configured. Use local mode.")


def _parse_json_response(response: str) -> list[dict]:
    """Extract JSON objects from LLM response text."""
    objects = []
    # Try direct JSON array
    try:
        data = json.loads(response)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "question" in data:
            return [data]
    except json.JSONDecodeError:
        pass

    # Try to find JSON objects with regex
    pattern = r'\{[^{}]*"question"[^{}]*"answer"[^{}]*\}'
    for match in re.finditer(pattern, response, re.DOTALL):
        try:
            obj = json.loads(match.group())
            if "question" in obj and "answer" in obj:
                objects.append(obj)
        except json.JSONDecodeError:
            continue

    return objects


# ============================================================================
# Data Augmentation
# ============================================================================

def augment_qa_pairs(
    qa_pairs: list[QAPair],
    paraphrase_factor: int = 2,
    seed: int = 42,
) -> list[QAPair]:
    """
    Augment QA pairs by paraphrasing questions using simple rules.
    More sophisticated augmentation should use an LLM.
    """
    random.seed(seed)
    augmented = list(qa_pairs)

    paraphrase_patterns = [
        ("是多少", ["是多少？", "怎么计算的？", "具体数字是？"]),
        ("是什么", ["是什么？", "什么意思？", "怎么理解？"]),
        ("怎么申请", ["怎么申请？", "申请的流程是？", "如何办理？"]),
        ("需要什么", ["需要什么？", "有什么要求？", "需要准备什么？"]),
    ]

    for qa in qa_pairs:
        user_msg = qa.messages[0]["content"]
        for pattern, variants in paraphrase_patterns:
            if pattern in user_msg:
                base = user_msg.replace(pattern, "")
                for v in variants[:paraphrase_factor]:
                    if v in user_msg:
                        continue
                    new_q = user_msg.replace(
                        next(w for w in user_msg.split() if pattern in w),
                        user_msg.split()[0] if user_msg.split() else "",
                    )
                    # Simpler approach: just swap the target phrase
                    new_question = user_msg
                    for old, new in [(pattern + "？", v), (pattern, v)]:
                        if old in new_question:
                            new_question = new_question.replace(old, new)
                            break

                    augmented.append(QAPair(
                        id=f"{qa.id}_aug{len(augmented)}",
                        messages=[
                            {"role": "user", "content": new_question},
                            qa.messages[1],  # same answer
                        ],
                        source_chunks=qa.source_chunks,
                        category=qa.category,
                    ))
                break
    return augmented


# ============================================================================
# I/O
# ============================================================================

def save_qa_pairs(qa_pairs: list[QAPair], filepath: str | Path):
    """Save QA pairs to JSON."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump([qa.to_dict() for qa in qa_pairs], f, ensure_ascii=False, indent=2)


def load_qa_pairs(filepath: str | Path) -> list[QAPair]:
    """Load QA pairs from JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        QAPair(
            id=d["id"],
            messages=d["messages"],
            source_chunks=d.get("source_chunks", []),
            category=d.get("category", ""),
        )
        for d in data
    ]
