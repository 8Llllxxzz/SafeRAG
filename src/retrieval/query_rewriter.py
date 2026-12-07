"""
SafeRAG - Query Rewriter

Rewrites user queries for better retrieval performance.
Supports rule-based expansion and LLM-based rewriting.
"""

import re
from typing import Optional


class QueryRewriter:
    """
    Query rewriting to improve retrieval recall.

    Usage:
        rewriter = QueryRewriter()
        rewritten = rewriter.rewrite("年假怎么算？")
        # → "年假是如何计算的 年假计算方法 年假天数规定"
    """

    def __init__(self, use_llm: bool = False, llm_model: str = ""):
        self.use_llm = use_llm
        self.llm_model = llm_model
        self._llm = None

    def rewrite(self, query: str) -> str:
        """
        Rewrite/expand a query for better retrieval.
        Returns the original query combined with expansion keywords.
        """
        if not query.strip():
            return query

        if self.use_llm:
            llm_expansion = self._llm_rewrite(query)
            return f"{query}\n{llm_expansion}"

        return self._rule_rewrite(query)

    def _rule_rewrite(self, query: str) -> str:
        """Rule-based query expansion for Chinese enterprise policy queries."""
        expansions = []

        # Question word → declarative expansion
        q_patterns = [
            (r"(.*)是多少[？?]?", r"\1的具体数值 金额 天数"),
            (r"(.*)怎么[算计][？?]?", r"\1的计算方式"),
            (r"(.*)怎么(办|处理|申请|操作)[？?]?", r"\1的办理流程 申请步骤"),
            (r"(.*)需要什么[？?]?", r"\1的申请条件 所需材料"),
            (r"(.*)可以(.*)吗[？?]?", r"\1能否\2 是否允许"),
            (r"(.*)是什么[？?]?", r"\1的定义 含义"),
            (r"(.*)包括哪些[？?]?", r"\1的包含内容 涵盖范围"),
            (r"(.*)有几天[？?]?", r"\1的天数 假期长度"),
            (r"(.*)的(条件|要求|标准|规定|政策)[？?]?", r"\1的条件和要求"),
        ]

        for pattern, expansion in q_patterns:
            match = re.match(pattern, query)
            if match:
                expansions.append(re.sub(pattern, expansion, query))
                break

        # Always add the original query as-is (without question marks)
        cleaned = re.sub(r"[？?！!。，,]", " ", query).strip()
        expansions.insert(0, cleaned)

        return " ".join(expansions)

    def _llm_rewrite(self, query: str) -> str:
        """Use an LLM to paraphrase and expand the query."""
        prompt = f"""将以下用户查询改写为1-3个检索关键词短语，用于在企业政策文档中搜索。
直接输出关键词，不要解释。

查询：{query}
关键词："""

        try:
            response = self._call_llm(prompt)
            # Extract keywords (first line or whole response)
            keywords = response.strip().split("\n")[0]
            return keywords
        except Exception:
            return self._rule_rewrite(query)

    def _call_llm(self, prompt: str) -> str:
        """Call a local LLM for query rewriting."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            model_path = "models/Qwen2.5-3B-Instruct"
            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
            )
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            outputs = model.generate(
                **inputs, max_new_tokens=64, temperature=0.3, do_sample=False
            )
            return tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as e:
            raise RuntimeError(f"LLM query rewriting failed: {e}")
