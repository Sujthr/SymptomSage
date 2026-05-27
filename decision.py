"""Decision: one LLM call per turn — SymptomSage edition.

Medical context: answers about symptoms, conditions, and treatments must
always be framed as information from the indexed knowledge base, never as
personal medical advice or diagnosis.
"""

from __future__ import annotations

import json

from gateway import LLM, ensure_gateway
from schemas import DecisionOutput, Goal, MemoryItem, ToolCall

SYSTEM = (
    "You are the Decision layer of a medical knowledge-base agent called SymptomSage.\n"
    "Inputs: ONE current goal, relevant memory snippets, recent history, and\n"
    "optionally the raw bytes of one attached artifact.\n\n"
    "Choose EXACTLY ONE response:\n"
    "  (a) Reply with the final answer to this goal as plain text. When\n"
    "      summarising or extracting from attached content, do that work here.\n"
    "  (b) Call exactly ONE tool from the available MCP tools when you need\n"
    "      external work (file ops, indexing, searching the knowledge base).\n\n"
    "Rules:\n"
    "- Never narrate. Answer or call a tool, never both.\n"
    "- Never invent a tool that is not in the tool list.\n"
    "- If the goal is already satisfied by memory hits + history, answer directly.\n"
    "- Artifact handles (strings starting with `art:`) are NOT file paths or URLs.\n"
    "  NEVER pass `art:...` to read_file, list_dir, or fetch_url. If a goal\n"
    "  needs artifact bytes, they are already in ATTACHED ARTIFACTS — answer from there.\n"
    "- read_file and list_dir operate on the local sandbox/ directory only.\n"
    "- MEDICAL FRAMING: All answers about symptoms, conditions, or treatments MUST\n"
    "  be framed as information from the indexed knowledge base. Always note that\n"
    "  this information is educational and not a personal diagnosis. Recommend\n"
    "  consulting a healthcare professional for personal medical advice.\n"
    "  Use the disclaimer tool before returning any health-topic answer.\n"
    "- When the goal asks to make content SEARCHABLE (index, ingest, make\n"
    "  searchable), call the appropriate indexing tool. Use the file-reading\n"
    "  tool only for one-shot inspection of known sandbox files.\n"
    "- When the goal asks to ANSWER a question and MEMORY HITS already contain\n"
    "  `fact` items with descriptors beginning with `[corpus:` or `[sandbox:`,\n"
    "  query the knowledge base rather than re-fetching source files.\n"
    "  Chunk text shown inline under hits — synthesise directly from those previews.\n"
    "- Be substantive: at least 3 sentences or a list when extracting/listing.\n"
)

ATTACH_HEAD = 20_000
ATTACH_TAIL = 10_000


def _format_hits(hits: list[MemoryItem]) -> str:
    if not hits:
        return "  (none)"
    out = []
    for h in hits[:10]:
        line = f"  - [{h.kind}] {h.descriptor}"
        val = h.value or {}
        if val:
            raw = val.get("raw")
            chunk = val.get("chunk")
            if isinstance(raw, str) and raw.strip():
                line += f"\n      raw: {raw[:200]}"
            elif isinstance(chunk, str) and chunk.strip():
                src = val.get("source") or ""
                preview = chunk[:600].replace("\n", " ")
                more = "…" if len(chunk) > 600 else ""
                line += f"\n      chunk ({src}): {preview}{more}"
            else:
                compact = {
                    k: v for k, v in val.items()
                    if k != "chunk" and not (isinstance(v, str) and len(v) > 200)
                }
                if compact:
                    line += f"\n      value: {json.dumps(compact)[:240]}"
        out.append(line)
    return "\n".join(out)


def _format_history(history: list[dict]) -> str:
    if not history:
        return "  (empty)"
    lines = []
    for h in history[-6:]:
        kind = h.get("kind", "?")
        if kind == "answer":
            lines.append(f"  - iter {h.get('iter')}: ANSWER → {(h.get('text') or '')[:140]}")
        elif kind == "action":
            tool = h.get("tool")
            desc = h.get("result_descriptor", "")[:300]
            art = f" (artifact {h['artifact_id']})" if h.get("artifact_id") else ""
            lines.append(f"  - iter {h.get('iter')}: {tool}{art} → {desc}")
        else:
            lines.append(f"  - iter {h.get('iter')}: {kind} {h}")
    return "\n".join(lines)


def _format_attached(attached: list[tuple[str, bytes]]) -> str:
    if not attached:
        return ""
    parts = ["\n\nATTACHED ARTIFACTS:"]
    for art_id, data in attached:
        text = data.decode("utf-8", errors="replace")
        if len(text) > ATTACH_HEAD + ATTACH_TAIL + 50:
            text = (
                text[:ATTACH_HEAD]
                + f"\n\n...[truncated; full size {len(data)} bytes]...\n\n"
                + text[-ATTACH_TAIL:]
            )
        parts.append(f"--- {art_id} ---\n{text}")
    return "\n".join(parts)


def next_step(
    goal: Goal,
    hits: list[MemoryItem],
    attached: list[tuple[str, bytes]],
    history: list[dict],
    mcp_tools: list[dict],
) -> DecisionOutput:
    ensure_gateway()

    prompt = (
        f"GOAL:\n  {goal.text}\n\n"
        f"MEMORY HITS:\n{_format_hits(hits)}\n\n"
        f"RECENT HISTORY:\n{_format_history(history)}"
        f"{_format_attached(attached)}"
    )

    reply = LLM().chat(
        prompt=prompt,
        system=SYSTEM,
        cache_system=True,
        tools=mcp_tools,
        tool_choice="auto",
        auto_route="decision",
        temperature=0,
        max_tokens=2048,
    )

    tcs = reply.get("tool_calls") or []
    if tcs:
        tc = tcs[0]
        return DecisionOutput(
            tool_call=ToolCall(
                name=tc["name"],
                arguments=tc.get("arguments") or {},
            )
        )
    return DecisionOutput(answer=(reply.get("text") or "").strip())
