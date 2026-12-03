"""Built-in tools. ``BUILTIN_TOOLS`` maps tool name -> Tool instance."""

from lmh.tools.base import Tool
from lmh.tools.builtin import code, files, memory, utility, web

BUILTIN_TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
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
    )
}

# Enabled when the config does not list tools explicitly. Shell and file writes
# are opt-in.
DEFAULT_TOOLS = [
    "web_search",
    "fetch_url",
    "python",
    "read_file",
    "list_files",
    "calculator",
    "current_datetime",
    "remember",
    "recall",
]

__all__ = ["BUILTIN_TOOLS", "DEFAULT_TOOLS"]
