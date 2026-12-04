"""Run traces: one JSON line per agent run in ``<data_dir>/traces/YYYY-MM-DD.jsonl``.

Each record holds the input history, the messages the run produced, tool calls
with timings, plan/memory/verification notices, usage and the model settings
used. Useful for debugging, for comparing models and settings, and as raw
material for fine-tuning data later. Disable with ``[harness] traces = false``.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lmh.protocol.events import AgentEvent
from lmh.protocol.messages import Message


class TraceWriter:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory).expanduser()

    def write(self, record: dict[str, Any]) -> None:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            day = datetime.now(UTC).strftime("%Y-%m-%d")
            with (self.directory / f"{day}.jsonl").open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            pass  # tracing must never break a run


class TraceBuilder:
    def __init__(self, history: list[Message], meta: dict[str, Any]) -> None:
        self.t0 = time.monotonic()
        self.record: dict[str, Any] = {
            "id": uuid.uuid4().hex[:16],
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            **meta,
            "input": [m.model_dump(exclude_defaults=True) for m in history],
            "tools": [],
            "notices": [],
        }
        self._tool_t: dict[str, float] = {}

    def observe(self, ev: AgentEvent) -> None:
        r = self.record
        if ev.type == "tool_end":
            r["tools"].append(
                {
                    "name": ev.call.name,
                    "arguments": ev.call.arguments,
                    "is_error": ev.is_error,
                    "duration_s": round(ev.duration_s, 3),
                    "output_chars": len(ev.output),
                }
            )
        elif ev.type in ("plan", "memory", "compacted", "verify"):
            r["notices"].append(ev.model_dump())
        elif ev.type == "error":
            r["error"] = ev.message
        elif ev.type == "turn_complete":
            r["output"] = [m.model_dump(exclude_defaults=True) for m in ev.new_messages]
            r["answer"] = ev.message.content
            r["steps"] = ev.steps
            r["usage"] = ev.usage.model_dump()

    def finish(self) -> dict[str, Any]:
        self.record["duration_s"] = round(time.monotonic() - self.t0, 3)
        self.record.setdefault("answer", None)
        return self.record
