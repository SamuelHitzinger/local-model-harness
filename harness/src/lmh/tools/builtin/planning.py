"""``update_plan``: a visible task list that keeps small models on track.

The plan lives in the run state; the agent shows it again after later tool
results so the model doesn't lose the thread on multi-step tasks.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel

from lmh.tools.base import ToolContext, ToolResult, tool

Status = Literal["pending", "in_progress", "done"]
MARK = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}


class PlanStep(BaseModel):
    step: str
    status: Status = "pending"


@tool
async def update_plan(
    steps: Annotated[
        list[PlanStep],
        "The full plan: every step with its status (pending, in_progress or done)",
    ],
    ctx: ToolContext,
) -> ToolResult:
    """Create or update your plan for a multi-step task. Send the whole list each time,
    marking steps done as you complete them. Skip this for simple one-step questions."""
    if not steps:
        return ToolResult("Error: the plan needs at least one step.", True)
    ctx.run_state["plan"] = [s.model_dump() for s in steps]
    return ToolResult("Plan updated:\n" + render_plan(ctx.run_state["plan"]))


def render_plan(plan: list[dict[str, str]]) -> str:
    return "\n".join(
        f"{MARK.get(s['status'], '[ ]')} {i}. {s['step']}" for i, s in enumerate(plan, 1)
    )


def unfinished(plan: list[dict[str, str]] | None) -> bool:
    return bool(plan) and any(s["status"] != "done" for s in plan or [])
