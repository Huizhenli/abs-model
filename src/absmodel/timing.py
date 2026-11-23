"""Small timing helper (context manager / decorator)."""
from __future__ import annotations

import functools
import time


class Timer:
    """``with Timer("label") as t: ...`` then read ``t.elapsed`` (seconds)."""

    def __init__(self, label: str = "", verbose: bool = False):
        self.label, self.verbose, self.elapsed = label, verbose, 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0
        if self.verbose:
            print(f"[{self.label}] {self.elapsed:.2f}s")

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            with Timer(self.label or fn.__name__, verbose=True):
                return fn(*a, **k)
        return wrapper
