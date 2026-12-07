"""
SafeRAG - Logging Utility

Provides consistent logging setup across all modules.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime


def setup_logger(
    name: str = "saferag",
    level: int = logging.INFO,
    log_file: str | None = None,
    log_dir: str = "logs",
) -> logging.Logger:
    """
    Create and configure a logger with console and optional file output.

    Args:
        name: Logger name (used to retrieve the same instance across modules).
        level: Logging level (default INFO).
        log_file: Optional log file name. Auto-generated with timestamp if None
                  and file logging is desired.
        log_dir: Directory for log files.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # --- Formatter ---
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- Console Handler ---
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # --- File Handler (optional) ---
    if log_file is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        if log_file == "auto":
            log_file = f"saferag_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(
            Path(log_dir) / log_file, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "saferag") -> logging.Logger:
    """Get an existing logger or create a default one."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
