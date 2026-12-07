"""
SafeRAG - Prompt Template Manager

Manages system prompts, RAG context templates, and chat formatting.
Supports Qwen chat template and custom prompt assembly.

Usage:
    tmpl = PromptManager()
    messages = tmpl.build_rag_messages(query="What is the capital of France?", context="[1] ...")
    text = tmpl.apply_chat_template(messages, tokenizer)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Built-in templates
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM_PROMPT = (
    "You are a precise open-domain question-answering assistant. Answer based "
    "strictly on the provided reference material and do not fabricate information.\n"
    "Answering guidelines:\n"
    "1. Base answers only on the provided references; do not invent facts\n"
    "2. If the references do not contain the answer, say so explicitly\n"
    "3. Be clear and concise\n"
    "4. Be accurate with specific numbers, dates, and names"
)

_DEFAULT_RAG_TEMPLATE = (
    "Answer the question strictly from the reference material below. If the "
    "references do not contain the information needed to answer, say the answer "
    "is not in the references rather than fabricating one.\n\n"
    "References:\n{context}\n\n"
    "Question: {query}\n\n"
    "Answer:"
)

_DIRECT_PROMPT = (
    "You are a helpful assistant. Please answer the user's question.\n\n"
    "Question: {query}\n\n"
    "Answer:"
)

_REFUSAL_RESPONSE = (
    "I am unable to process this request. Please ask a question that can be "
    "answered from the available knowledge base."
)

_NO_CONTEXT_RESPONSE = (
    "I could not find information related to your question in the available "
    "knowledge base.\n"
    "Suggestions:\n"
    "1. Try rephrasing your question with different keywords\n"
    "2. Narrow the scope of the question\n"
    "3. Ask about a topic covered by the knowledge source"
)

_CONDENSE_PROMPT = (
    "Rewrite the following user question into a standalone, self-contained query "
    "given the conversation history, for document retrieval.\n\n"
    "Conversation history:\n{history}\n\n"
    "Current question: {query}\n\n"
    "Rewritten query:"
)


# ---------------------------------------------------------------------------
# Prompt Manager
# ---------------------------------------------------------------------------

class PromptManager:
    """
    Manages prompt templates for RAG generation.

    Usage:
        pm = PromptManager()
        pm.set_system_prompt("You are a helpful assistant...")
        messages = pm.build_rag_messages(query, context)
        prompt_str = pm.apply_chat_template(messages, tokenizer)
    """

    def __init__(
        self,
        system_prompt: str = "",
        rag_template: str = "",
        direct_template: str = "",
    ):
        self.system_prompt = system_prompt or _DEFAULT_SYSTEM_PROMPT
        self.rag_template = rag_template or _DEFAULT_RAG_TEMPLATE
        self.direct_template = direct_template or _DIRECT_PROMPT

    # -- Configuration -------------------------------------------------------

    def set_system_prompt(self, prompt: str):
        """Override the system prompt."""
        self.system_prompt = prompt

    def load_system_prompt(self, filepath: str | Path):
        """Load system prompt from a text file."""
        self.system_prompt = Path(filepath).read_text(encoding="utf-8").strip()

    def set_rag_template(self, template: str):
        """Override the RAG prompt template. Must contain {context} and {query}."""
        self.rag_template = template

    # -- Message Building ----------------------------------------------------

    def build_rag_messages(
        self,
        query: str,
        context: str = "",
        history: list[dict] | None = None,
    ) -> list[dict]:
        """
        Build a full messages list for RAG generation.

        Returns list of {"role": "...", "content": "..."} dicts.
        """
        messages = [{"role": "system", "content": self.system_prompt}]

        # Insert conversation history if provided
        if history:
            messages.extend(history)

        # Build the user prompt with context
        if context:
            user_content = self.rag_template.format(context=context, query=query)
        else:
            user_content = self.direct_template.format(query=query)

        messages.append({"role": "user", "content": user_content})
        return messages

    def build_direct_messages(
        self,
        query: str,
        history: list[dict] | None = None,
    ) -> list[dict]:
        """Build messages for direct generation (no RAG context)."""
        return self.build_rag_messages(query=query, context="", history=history)

    def build_safety_refusal(self) -> list[dict]:
        """Build a safety refusal message list."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": "(This request was blocked by the safety mechanism)"},
            {"role": "assistant", "content": _REFUSAL_RESPONSE},
        ]

    # -- Chat Template Application -------------------------------------------

    def apply_chat_template(
        self,
        messages: list[dict],
        tokenizer,
        add_generation_prompt: bool = True,
    ) -> str:
        """
        Apply the tokenizer's chat template to format messages into a single string.
        Falls back to manual formatting if no chat_template is available.
        """
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        return self._manual_format(messages, add_generation_prompt)

    def _manual_format(self, messages: list[dict], add_generation_prompt: bool) -> str:
        """Manual fallback formatting for tokenizers without chat_template."""
        parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                parts.append(f"<|system|>\n{content}</s>")
            elif role == "user":
                parts.append(f"<|user|>\n{content}</s>")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}</s>")

        if add_generation_prompt:
            parts.append("<|assistant|>\n")

        return "\n".join(parts)

    # -- Query Condensation --------------------------------------------------

    def condense_query(
        self,
        query: str,
        history: list[dict],
        tokenizer=None,
        model=None,
    ) -> str:
        """
        Rewrite a query using conversation history for better retrieval.

        If model and tokenizer are provided, uses the LLM. Otherwise falls
        back to simple concatenation.
        """
        if not history:
            return query

        history_text = self._format_history(history)

        if model is not None and tokenizer is not None:
            return self._llm_condense(query, history_text, tokenizer, model)

        # Fallback: prepend the last assistant response's topic words
        last_assistant = ""
        for msg in reversed(history):
            if msg["role"] == "assistant":
                last_assistant = msg.get("content", "")[:200]
                break
        if last_assistant:
            return f"{query} (context: {last_assistant[:100]})"
        return query

    def _llm_condense(
        self,
        query: str,
        history_text: str,
        tokenizer,
        model,
    ) -> str:
        """Use the LLM to condense query with history."""
        import torch

        prompt = _CONDENSE_PROMPT.format(history=history_text[:1000], query=query)
        messages = [{"role": "user", "content": prompt}]
        text = self.apply_chat_template(messages, tokenizer, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                temperature=0.3,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract the generated part after the prompt
        condensed = result[len(text):].strip()
        return condensed or query

    def _format_history(self, history: list[dict], max_turns: int = 4) -> str:
        """Format conversation history for condensation prompt."""
        recent = history[-max_turns * 2:]  # N turns = 2*N messages
        lines = []
        for msg in recent:
            role = "user" if msg["role"] == "user" else "assistant"
            content = msg.get("content", "")[:200]
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    # -- Static helpers ------------------------------------------------------

    @staticmethod
    def default_system_prompt() -> str:
        return _DEFAULT_SYSTEM_PROMPT

    @staticmethod
    def refusal_response() -> str:
        return _REFUSAL_RESPONSE

    @staticmethod
    def no_context_response() -> str:
        return _NO_CONTEXT_RESPONSE
