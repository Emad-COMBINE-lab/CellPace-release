"""Console output and local run logs."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from rich.logging import RichHandler

from .common import is_main_process

_logger = logging.getLogger("cellpace")
_logger.setLevel(logging.INFO)
_logger.propagate = False
_logger.handlers[:] = [RichHandler(show_level=False, show_time=False, show_path=False)]


def log_print(message: str) -> None:
    if is_main_process():
        _logger.info(message)


@contextmanager
def run_log(path: Path) -> Iterator[None]:
    """Write messages for a single command, closing the file on failure as well."""
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    _logger.addHandler(handler)
    try:
        yield
    finally:
        _logger.removeHandler(handler)
        handler.close()
