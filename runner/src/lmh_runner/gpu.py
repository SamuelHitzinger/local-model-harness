from __future__ import annotations

import asyncio
import shutil
from typing import Any

_FIELDS = "name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"


async def gpu_stats() -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    proc = await asyncio.create_subprocess_exec(
        exe, f"--query-gpu={_FIELDS}", "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )  # fmt: skip
    out, _ = await proc.communicate()
    gpus = []
    for line in out.decode().strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        name, used, total, util, temp, power = parts
        gpus.append(
            {
                "name": name,
                "memory_used_mib": _num(used),
                "memory_total_mib": _num(total),
                "utilization_pct": _num(util),
                "temperature_c": _num(temp),
                "power_w": _num(power),
            }
        )
    return gpus


def _num(s: str) -> float | None:
    try:
        return float(s)
    except ValueError:
        return None
