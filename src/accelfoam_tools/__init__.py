"""AccelFOAM domain tools.

Importable without any agent harness: an MCP server, a notebook or a script
can use these directly. Nothing in this package imports the harness.
"""
from .registry import IMPLEMENTATIONS, SCHEMAS, metadata, tool_schemas

__all__ = ["IMPLEMENTATIONS", "SCHEMAS", "metadata", "tool_schemas"]
