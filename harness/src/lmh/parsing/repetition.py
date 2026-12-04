"""Detect degenerate repetition while a response streams.

Small models sometimes fall into a loop and emit the same block over and over
until the token limit, which wastes minutes per request on slow hardware. The
guard looks at the tail of the stream: if it consists of one unit of text repeated
back to back (``unit * k``), long enough that legitimate output practically never
does that, the stream can be cut and the repeats dropped.

Thresholds: a unit of ``p`` characters must repeat ``max(min_repeats,
ceil(min_span / p))`` times in a row, so short units need many repeats (a line of
dashes, a 20-char phrase x 40) and long ones few (a 400-char paragraph x 3).
Shorter periods (``=====``) are seen as multiples of ``min_unit``, so a separator
line only counts once it runs past ``min_span`` characters; whitespace never counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class RepetitionGuard:
    min_unit: int = 8
    max_unit: int = 500
    min_span: int = 1200
    min_repeats: int = 3
    check_every: int = 64
    _buf: str = field(default="", repr=False)
    _since: int = field(default=0, repr=False)
    unit: str | None = None  # set once triggered
    repeats: int = 0

    def feed(self, text: str) -> bool:
        """Add streamed text; True once the tail is a degenerate loop."""
        if self.unit is not None:
            return True
        self._buf = (self._buf + text)[-(self.max_unit * self.min_repeats + self.min_span) :]
        self._since += len(text)
        if self._since < self.check_every:
            return False
        self._since = 0
        return self._check()

    def _check(self) -> bool:
        buf = self._buf
        n_buf = len(buf)
        for p in range(self.min_unit, self.max_unit + 1):
            if p * self.min_repeats > n_buf:
                break  # no longer unit fits min_repeats times
            k = max(self.min_repeats, math.ceil(self.min_span / p))
            if p * k > n_buf:
                continue  # (p * k is not monotonic in p: a longer unit may still fit)
            # Cheap filter: a tail with period p repeats its last characters p back.
            if buf[-1] != buf[-1 - p] or buf[-2] != buf[-2 - p] or buf[-3] != buf[-3 - p]:
                continue
            unit = buf[-p:]
            if not unit.strip():
                continue
            if buf.endswith(unit * k):
                # Count all repeats (for trimming), the unit at its smallest period.
                n = k
                while buf.endswith(unit * (n + 1)):
                    n += 1
                self.unit, self.repeats = unit, n
                return True
        return False

    @property
    def excess_chars(self) -> int:
        """Characters to drop to keep a single copy of the repeated unit."""
        return len(self.unit) * (self.repeats - 1) if self.unit else 0
