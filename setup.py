"""EdgeSafeRAG - Multi-layer Defense Retrieval-Augmented Generation Framework.

A safety-focused RAG system for open-domain English question answering,
featuring a four-layer defense architecture: input screening, retrieval
filtering, in-generation monitoring, and output-level circuit breaking.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    install_requires = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#") and not line.startswith("--")
    ]

setup(
    name="edgesaferag",
    version="1.0.0",
    author="EdgeSafeRAG authors",
    description="Four-layer defense framework for retrieval-augmented generation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/EdgeSafeRAG",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.10",
    install_requires=install_requires,
    extras_require={
        "gpu": [
            "faiss-gpu>=1.7.4",
            "flash-attn>=2.5.0",
            "xformers>=0.0.25",
        ],
        "eval": [
            "rouge-score>=0.1.2",
            "nltk>=3.8",
            "jieba>=0.42",
        ],
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "ruff>=0.3.0",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Security",
    ],
)
