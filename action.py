"""Action: MCP dispatcher — no LLM, pure dispatch."""

from __future__ import annotations

import json
from typing import Any

from mcp import ClientSession

import artifacts
from schemas import ToolCall

ARTIFACT_THRESHOLD_BYTES = 4096


def _result_to_text(result: Any) -> str:
    if not getattr(result, "content", None):
        return ""
    parts: list[str] = []
    for c in result.content:
        text = getattr(c, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(c))
    return "\n".join(parts)


async def execute(
    session: ClientSession,
    tool_call: ToolCall,
) -> tuple[str, str | None]:
    for arg_name in ("path", "url"):
        v = tool_call.arguments.get(arg_name)
        if isinstance(v, str) and v.startswith("art:"):
            return (
                f"ERROR: {arg_name}={v!r} is an artifact handle, not a "
                f"path/URL. Artifact bytes are attached by Perception when "
                f"needed — answer from ATTACHED ARTIFACTS instead of calling "
                f"{tool_call.name}.",
                None,
            )

    result = await session.call_tool(tool_call.name, arguments=tool_call.arguments)
    text = _result_to_text(result)
    nbytes = len(text.encode("utf-8"))

    if nbytes > ARTIFACT_THRESHOLD_BYTES:
        art_id = artifacts.put(
            text.encode("utf-8"),
            content_type="text/plain",
            source=f"mcp:{tool_call.name}",
            descriptor=f"{tool_call.name}({json.dumps(tool_call.arguments)[:80]}) → {nbytes} bytes",
        )
        descriptor = (
            f"[artifact {art_id}, {nbytes} bytes] preview: "
            + text[:240].replace("\n", " ")
            + ("..." if nbytes > 240 else "")
        )
        return descriptor, art_id

    return text, None
