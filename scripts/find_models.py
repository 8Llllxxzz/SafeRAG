#!/usr/bin/env python3
"""
EdgeSafeRAG - local model discovery helper.

Scans the repository's ``models/`` directory and the standard Hugging Face
cache for downloaded model directories.

Usage:
    python scripts/find_models.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = [
    ROOT / "models",
    Path.home() / ".cache" / "huggingface" / "hub",
]
MARKERS = ("config.json", "adapter_config.json")


def scan_models() -> list[dict]:
    found: list[dict] = []
    for base in SCAN_DIRS:
        if not base.exists():
            continue
        for child in sorted(base.iterdir()):
            if not child.is_dir():
                continue
            if not any((child / m).exists() for m in MARKERS):
                continue
            size_mb = sum(f.stat().st_size for f in child.rglob("*")
                          if f.is_file()) / 1e6
            found.append({"name": child.name, "path": str(child),
                          "size_mb": round(size_mb, 1), "source": str(base)})
    return found


def main() -> None:
    models = scan_models()
    if not models:
        print("No local model directories found.")
        print("Place generator weights under models/ or let transformers "
              "download them from the Hugging Face Hub.")
        return
    for m in models:
        print(f"{m['name']}\n  path:   {m['path']}\n  size:   "
              f"{m['size_mb']:.0f} MB\n  source: {m['source']}\n")


if __name__ == "__main__":
    main()
