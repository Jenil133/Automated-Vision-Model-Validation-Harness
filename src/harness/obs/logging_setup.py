from __future__ import annotations

import json
import logging

from rich.logging import RichHandler


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({"ts": self.formatTime(record), "level": record.levelname,
                           "logger": record.name, "message": record.getMessage()})


def setup(verbose: bool = False, json_logs: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    h: logging.Handler
    if json_logs:
        h = logging.StreamHandler()
        h.setFormatter(_JsonFormatter())
    else:
        h = RichHandler(rich_tracebacks=False, show_path=False)
    logging.basicConfig(level=level, format="%(message)s", handlers=[h], force=True)
