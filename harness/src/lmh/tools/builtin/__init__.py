"""Built-in tools. ``BUILTIN_TOOLS`` maps tool name -> Tool instance."""

from lmh.tools.base import Tool
from lmh.tools.builtin import code, files, memory, planning, research, utility, web

BUILTIN_TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        research.research,
        web.web_search,
        web.fetch_url,
        code.python,
        code.shell,
        files.read_file,
        files.write_file,
        files.list_files,
        files.edit_file,
        utility.calculator,
        utility.current_datetime,
        memory.remember,
        memory.recall,
        memory.search_notes,
        planning.update_plan,
    )
}

# Enabled when the config does not list tools explicitly. Shell and file writes
# are opt-in. calculator and current_datetime are opt-in too: the date is in the
# system prompt, and an offered calculator made Apertus 8B stop reasoning through
# math problems (it calls it instead, and gets them wrong more often).
DEFAULT_TOOLS = [
    "research",
    "web_search",
    "fetch_url",
    "python",
    "read_file",
    "list_files",
    "remember",
    "recall",
]

__all__ = ["BUILTIN_TOOLS", "DEFAULT_TOOLS"]
