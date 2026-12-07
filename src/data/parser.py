"""
SafeRAG - Document Parser

Parses .docx, .pdf, .txt, .md files into structured text with metadata.
"""

from pathlib import Path
import re


class Document:
    """Structured document with parsed content and metadata."""

    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)
        self.filename = self.filepath.name
        self.suffix = self.filepath.suffix.lower()
        self.raw_text = ""
        self.sections: list[dict] = []  # [{"heading": str, "level": int, "content": str}]
        self.tables: list[list[list[str]]] = []

    def __repr__(self) -> str:
        return f"Document({self.filename}, sections={len(self.sections)}, chars={len(self.raw_text)})"


def parse(filepath: str | Path) -> Document:
    """
    Parse a document into structured form. Auto-detects format from file extension.

    Args:
        filepath: Path to .docx, .pdf, .txt, or .md file.

    Returns:
        Document object with sections, tables, and raw text.
    """
    doc = Document(filepath)

    if doc.suffix == ".docx":
        _parse_docx(doc)
    elif doc.suffix == ".pdf":
        _parse_pdf(doc)
    elif doc.suffix in (".txt", ".md"):
        _parse_text(doc)
    else:
        raise ValueError(f"Unsupported format: {doc.suffix}")

    return doc


def _parse_docx(doc: Document):
    """Parse .docx using python-docx."""
    try:
        from docx import Document as DocxReader
    except ImportError:
        raise ImportError("python-docx is required for .docx parsing. pip install python-docx")

    reader = DocxReader(str(doc.filepath))
    paragraphs = []
    tables = []

    for element in reader.element.body:
        # Tables
        if element.tag.endswith("}tbl"):
            table = reader.tables[len(tables)] if len(tables) < len(reader.tables) else None
            if table is not None:
                rows = []
                for row in table.rows:
                    rows.append([cell.text.strip() for cell in row.cells])
                tables.append(rows)
                paragraphs.append("[TABLE]")
            continue

        # Paragraphs
        for para in reader.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style_name = para.style.name if para.style else ""

            # Detect headings
            if "Heading" in style_name or "heading" in style_name:
                level_match = re.search(r"\d+", style_name)
                level = int(level_match.group()) if level_match else 1
                doc.sections.append({"heading": text, "level": min(level, 4), "content": ""})
            elif doc.sections:
                # Append to last section's content
                if doc.sections[-1]["content"]:
                    doc.sections[-1]["content"] += "\n" + text
                else:
                    doc.sections[-1]["content"] = text
            paragraphs.append(text)

    doc.raw_text = "\n\n".join(paragraphs)
    doc.tables = tables


def _parse_pdf(doc: Document):
    """Parse .pdf using PyMuPDF (preferred) or pdfplumber (fallback)."""
    text = ""
    try:
        import fitz  # PyMuPDF
        reader = fitz.open(str(doc.filepath))
        for page in reader:
            text += page.get_text() + "\n"
        reader.close()
    except ImportError:
        try:
            import pdfplumber
            with pdfplumber.open(str(doc.filepath)) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t:
                        text += t + "\n"
        except ImportError:
            raise ImportError(
                "PyMuPDF or pdfplumber required for PDF. pip install pymupdf"
            )

    doc.raw_text = text.strip()
    doc.sections = _split_by_headings(doc.raw_text)


def _parse_text(doc: Document):
    """Parse plain text or markdown."""
    text = doc.filepath.read_text(encoding="utf-8").strip()

    if doc.suffix == ".md":
        doc.sections = _parse_markdown(text)
    else:
        doc.sections = _split_by_headings(text)

    doc.raw_text = text


def _split_by_headings(text: str) -> list[dict]:
    """Infer sections from text patterns like '第一章', '一、', '1.1' etc."""
    patterns = [
        (r"^第[一二三四五六七八九十百\d]+章\s*.+", 1),
        (r"^第[一二三四五六七八九十百\d]+节\s*.+", 2),
        (r"^[一二三四五六七八九十]、.+", 1),
        (r"^\d+[\.\、]\d*\s*.+", 1),
        (r"^[A-Z][A-Za-z\s]+$", 1),  # ALL CAPS headings
    ]

    lines = text.split("\n")
    sections: list[dict] = []
    current_content: list[str] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        matched = False
        for pattern, level in patterns:
            if re.match(pattern, line) and len(line) < 80:
                if current_content or sections:
                    if sections and not sections[-1].get("content"):
                        sections[-1]["content"] = "\n".join(current_content).strip()
                    elif current_content:
                        sections.append({"heading": "", "level": 0, "content": "\n".join(current_content).strip()})
                    current_content = []
                sections.append({"heading": line, "level": level, "content": ""})
                matched = True
                break

        if not matched:
            current_content.append(line)

    # Final section content
    if current_content:
        if sections and not sections[-1].get("content"):
            sections[-1]["content"] = "\n".join(current_content).strip()
        else:
            sections.append({"heading": "", "level": 0, "content": "\n".join(current_content).strip()})

    # If no headings detected, treat entire text as one section
    if not sections:
        sections = [{"heading": "", "level": 0, "content": text}]

    return sections


def _parse_markdown(text: str) -> list[dict]:
    """Parse markdown headings (# ## ###) into section hierarchy."""
    sections: list[dict] = []
    current_content: list[str] = []

    for line in text.split("\n"):
        heading_match = re.match(r"^(#{1,4})\s+(.+)", line)
        if heading_match:
            if current_content:
                if sections and not sections[-1].get("content"):
                    sections[-1]["content"] = "\n".join(current_content).strip()
                current_content = []
            level = len(heading_match.group(1))
            sections.append({
                "heading": heading_match.group(2).strip(),
                "level": level,
                "content": "",
            })
        else:
            current_content.append(line)

    if current_content:
        if sections and not sections[-1].get("content"):
            sections[-1]["content"] = "\n".join(current_content).strip()
    elif not sections:
        sections = [{"heading": "", "level": 0, "content": text}]

    return sections
