"""
utils/logging_conf.py
=====================
Logging konsisten untuk seluruh modul. Pakai get_logger(__name__) di tiap modul.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                          datefmt="%H:%M:%S")
    )
    root = logging.getLogger("trimodal")
    root.setLevel(level)
    root.addHandler(handler)
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    # Pastikan semua logger berada di bawah namespace "trimodal"
    short = name.split(".")[-1]
    return logging.getLogger(f"trimodal.{short}")
