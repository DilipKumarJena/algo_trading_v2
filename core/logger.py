"""
Structured logger - outputs JSON-formatted logs to file + console.
Supports separate trade, signal, and error log streams.
"""

import logging
import logging.handlers
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON for log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        if hasattr(record, "extra"):
            payload.update(record.extra)
        return json.dumps(payload)


def _make_handler(filename: str, max_bytes: int = 50 * 1024 * 1024, backup_count: int = 10) -> logging.Handler:
    handler = logging.handlers.RotatingFileHandler(
        LOG_DIR / filename,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8"
    )
    handler.setFormatter(JSONFormatter())
    return handler


def _console_handler() -> logging.Handler:
    handler = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )
    handler.setFormatter(fmt)
    return handler


def get_logger(name: str, level: int = logging.DEBUG) -> logging.Logger:
    logger = logging.getLogger(f"algotrader.{name}")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    logger.addHandler(_make_handler("system.log"))
    logger.addHandler(_console_handler())
    logger.propagate = False
    return logger


def get_trade_logger() -> logging.Logger:
    """Dedicated logger for trade events - written to trades.log."""
    logger = logging.getLogger("algotrader.trades")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.addHandler(_make_handler("trades.log"))
    logger.addHandler(_console_handler())
    logger.propagate = False
    return logger


def get_signal_logger() -> logging.Logger:
    """Dedicated logger for strategy signals - written to signals.log."""
    logger = logging.getLogger("algotrader.signals")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.addHandler(_make_handler("signals.log"))
    logger.addHandler(_console_handler())
    logger.propagate = False
    return logger


class TradeLogAdapter(logging.LoggerAdapter):
    """Adapter that injects structured trade metadata into every log call."""

    def process(self, msg, kwargs):
        extra = kwargs.pop("extra", {})
        kwargs["extra"] = {"extra": extra}
        return msg, kwargs


def log_trade(event: str, **kwargs):
    """Convenience: log_trade('ORDER_PLACED', symbol='NIFTY24JAN18000CE', qty=50)"""
    logger = get_trade_logger()
    payload = {"event": event, **kwargs}
    logger.info(json.dumps(payload))


def log_signal(signal_type: str, **kwargs):
    """Convenience: log_signal('BUY_CE', strike=18000, reason='breakout')"""
    logger = get_signal_logger()
    payload = {"event": signal_type, **kwargs}
    logger.info(json.dumps(payload))
