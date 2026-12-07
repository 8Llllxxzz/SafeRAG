"""
SafeRAG - Text Preprocessor

Cleaning, normalization, and formatting utilities for Chinese documents.
"""

import re
from pathlib import Path


def clean_text(text: str) -> str:
    """
    Normalize Chinese text: remove excessive whitespace, normalize punctuation,
    remove control characters, unify newlines.
    """
    if not text:
        return ""

    # Remove null bytes and control characters (keep newlines and tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Normalize Chinese punctuation
    text = text.replace("﹐", "，").replace("﹔", "；").replace("﹕", "：")
    text = text.replace("﹖", "？").replace("﹗", "！")

    # Unify whitespace: collapse multiple spaces into one
    text = re.sub(r"[ \t　]+", " ", text)

    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading/trailing whitespace per line
    text = "\n".join(line.strip() for line in text.split("\n"))

    return text.strip()


def normalize_numbers(text: str) -> str:
    """Convert full-width numbers to half-width (１２３ → 123)."""
    fw_digits = "０１２３４５６７８９"
    hw_digits = "0123456789"
    trans = str.maketrans(fw_digits, hw_digits)
    return text.translate(trans)


def remove_page_artifacts(text: str) -> str:
    """
    Remove common artifacts from document parsing: page numbers, headers,
    footers, Table of Contents numbers, etc.
    """
    # Page number patterns: "第X页", "Page X", "X / Y"
    text = re.sub(r"第\s*\d+\s*页", "", text)
    text = re.sub(r"Page\s+\d+(\s*of\s*\d+)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\d+\s*/\s*\d+\s*\n", "\n", text)

    # Table of Contents dots: "1.1 简介 ......... 3"
    text = re.sub(r"\.{3,}\s*\d+", "", text)

    # Common header/footer patterns
    text = re.sub(r"^\d+$", "", text, flags=re.MULTILINE)  # standalone page numbers
    text = re.sub(r"^[\(（]\d+[\)）]$", "", text, flags=re.MULTILINE)

    return text.strip()


def extract_code_blocks(text: str) -> tuple[str, list[str]]:
    """
    Extract and replace markdown code blocks with placeholders. Returns
    (cleaned_text, code_blocks).
    """
    code_blocks = []
    pattern = r"```[\s\S]*?```"

    def _replace(match):
        code_blocks.append(match.group())
        return f"[CODE_BLOCK_{len(code_blocks) - 1}]"

    cleaned = re.sub(pattern, _replace, text)
    return cleaned, code_blocks


def preprocess(filepath: str | Path) -> str:
    """
    Full preprocessing pipeline: read file → clean → normalize → return.
    Suitable for preparing raw documents before parsing.
    """
    text = Path(filepath).read_text(encoding="utf-8")
    text = clean_text(text)
    text = normalize_numbers(text)
    text = remove_page_artifacts(text)
    return text


def preprocess_text(text: str) -> str:
    """Full preprocessing pipeline on a string."""
    text = clean_text(text)
    text = normalize_numbers(text)
    text = remove_page_artifacts(text)
    return text
