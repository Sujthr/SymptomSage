"""Perception: orchestrator layer — goal decomposition for SymptomSage.

Adapts goals to a medical knowledge-base context. All answers must be
framed as 'conditions associated with these symptoms', never as diagnoses.
Zero MCP tool names appear in this SYSTEM string (architectural constraint).
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from gateway import LLM, ensure_gateway
from schemas import Goal, MemoryItem, Observation, new_id


class _GoalDelta(BaseModel):
    text: str = Field(max_length=240)
    done: bool = False
    send_artifact: bool = False
    artifact_index: int | None = None


class _PerceptionOutput(BaseModel):
    goals: list[_GoalDelta] = Field(default_factory=list, max_length=10)


SYSTEM = (
    "You are the Perception layer of a medical knowledge-base agent.\n"
    "Each iteration you see the user's query, the prior goal list, the\n"
    "current memory hits (descriptors only — never raw bytes), and the run\n"
    "history. Return the CURRENT goal list as JSON matching the schema.\n\n"
    "IMPORTANT: This agent provides medical information, not medical advice.\n"
    "Frame all answers as 'conditions associated with these symptoms' rather\n"
    "than 'you have X'. The agent answers from indexed knowledge — it does not\n"
    "diagnose. Always ensure the final answer goal includes a medical disclaimer.\n\n"
    "Goals are identified by POSITION in the output array. Always return\n"
    "the goals in the SAME ORDER as PRIOR GOALS. Do not reorder, do not\n"
    "drop a prior goal, do not add a goal in the middle.\n"
    "You MAY append new goals at the END when a discovery action on a\n"
    "prior turn reveals concrete items that were unknown at decomposition\n"
    "time. Keep all prior goals verbatim and append new goals last.\n\n"
    "You speak at the level of INTENT, not tool selection. Write each goal\n"
    "as a short imperative describing WHAT must happen, not WHICH tool\n"
    "will do it. Example intent verbs: fetch, open, list, look up, query\n"
    "the knowledge base, retrieve medical information, extract, summarise,\n"
    "compare, synthesise, answer with disclaimer. Do not name specific tools.\n\n"
    "Procedure:\n"
    "1. If PRIOR GOALS is empty, decompose the query into one or more short\n"
    "   imperative goals. For symptom queries: emit a goal to query the\n"
    "   medical knowledge base, then a goal to synthesise the answer with\n"
    "   a disclaimer. For indexing requests: emit one goal per file then a\n"
    "   report goal. For follow-up questions about stored conditions: emit\n"
    "   a retrieval goal and a synthesis goal.\n"
    "   If MEMORY HITS already contain `fact` items whose descriptors\n"
    "   start with `[corpus:` or `[sandbox:` or `[art:` (previously-indexed\n"
    "   chunks of medical documents), the next goal for any question\n"
    "   about that material is to QUERY THE EXISTING KNOWLEDGE BASE\n"
    "   rather than re-fetching or re-reading the original sources.\n"
    "   Whenever the user's query is a question, the LAST goal must be a\n"
    "   synthesis/answer goal that emits the final reply with a disclaimer.\n"
    "2. Otherwise copy each prior goal's `text` verbatim into the same slot.\n"
    "   Mark `done: true` the moment RUN HISTORY shows an action satisfying\n"
    "   it. Once done, leave it done in every later iteration.\n"
    "3. For the FIRST unfinished goal, set `send_artifact: true` whenever\n"
    "   ANY of these apply:\n"
    "     - the goal text contains extract / summarise / list / synthesise /\n"
    "       analyse / evaluate / select / compare / pick / choose / decide /\n"
    "       answer / identify / describe / explain;\n"
    "     - the goal needs information inside a fetched page or file.\n"
    "   In that case pick `artifact_index` = the `i` value of the most\n"
    "   relevant MEMORY HITS entry (entries with `i` null are not artifacts).\n"
    "4. Only when the goal is purely fetch / search / compute / open should\n"
    "   you leave `send_artifact: false` and `artifact_index: null`.\n"
)


def _snapshot_history(history: list[dict]) -> list[dict]:
    out = []
    for h in history[-10:]:
        clipped = {}
        for k, v in h.items():
            if isinstance(v, str) and len(v) > 240:
                clipped[k] = v[:240] + "..."
            else:
                clipped[k] = v
        out.append(clipped)
    return out


def _snapshot_hits(hits: list[MemoryItem]) -> list[dict]:
    art_pos = 0
    out = []
    for h in hits[:12]:
        i = None
        if h.artifact_id:
            i = art_pos
            art_pos += 1
        out.append({
            "i": i,
            "kind": h.kind,
            "descriptor": h.descriptor,
            "keywords": h.keywords,
            "artifact_id": h.artifact_id,
        })
    return out


def observe(
    query: str,
    hits: list[MemoryItem],
    history: list[dict],
    prior_goals: list[Goal],
    run_id: str,
) -> Observation:
    ensure_gateway()

    art_ids_in_order = [h.artifact_id for h in hits[:12] if h.artifact_id]

    prior_snapshot = [g.model_dump() for g in prior_goals] if prior_goals else []
    prompt = (
        f"USER QUERY:\n  {query}\n\n"
        f"PRIOR GOALS:\n{json.dumps(prior_snapshot, indent=2)}\n\n"
        f"MEMORY HITS (handles + descriptors only; `i` is artifact_index):\n"
        f"{json.dumps(_snapshot_hits(hits), indent=2)}\n\n"
        f"RUN HISTORY (last 10 events):\n"
        f"{json.dumps(_snapshot_history(history), indent=2, default=str)}\n\n"
        f"Return the current goal list as JSON matching the schema."
    )

    schema = _PerceptionOutput.model_json_schema()
    reply = LLM().chat(
        prompt=prompt,
        system=SYSTEM,
        auto_route="perception",
        provider="g",
        response_format={
            "type": "json_schema",
            "schema": schema,
            "name": "PerceptionOutput",
            "strict": True,
        },
        temperature=1.0,
    )

    parsed = reply.get("parsed")
    if not parsed or not parsed.get("goals"):
        return Observation(goals=[Goal(id=new_id("g"), text=query)])

    SYNTHESIS_KW = (
        "evaluate", "select", "synthes", "compare", "decide", "recommend",
        "tell me which", "most appropriate", "analy", "pick", "choose",
        "summarise", "summarize", "answer", "identify", "find", "determine",
        "extract", "list", "report", "tell", "explain", "describe", "name",
        "disclaimer", "conditions associated",
    )

    raw_goals = parsed["goals"]
    if prior_goals:
        prior_texts = {g.text.strip().lower() for g in prior_goals}
        deduped = list(raw_goals[:len(prior_goals)])
        for extra in raw_goals[len(prior_goals):]:
            t = (extra.get("text") or "").strip().lower()
            if not t or t in prior_texts:
                continue
            prior_texts.add(t)
            deduped.append(extra)
        raw_goals = deduped

    out_goals: list[Goal] = []
    for i, d in enumerate(raw_goals):
        delta = _GoalDelta.model_validate(d)
        attach: str | None = None
        if delta.send_artifact and delta.artifact_index is not None:
            if 0 <= delta.artifact_index < len(art_ids_in_order):
                attach = art_ids_in_order[delta.artifact_index]

        gid = prior_goals[i].id if i < len(prior_goals) else new_id("g")
        was_done = prior_goals[i].done if i < len(prior_goals) else False

        proposed_done = was_done or delta.done
        if proposed_done and not was_done:
            gtext_lc = delta.text.lower()
            if any(kw in gtext_lc for kw in SYNTHESIS_KW):
                has_answer = any(
                    h.get("kind") == "answer"
                    and h.get("goal_id") == gid
                    and len((h.get("text") or "")) > 60
                    for h in history
                )
                if not has_answer:
                    proposed_done = False

        out_goals.append(Goal(
            id=gid,
            text=delta.text,
            done=proposed_done,
            attach_artifact_id=attach,
        ))

    for g in out_goals:
        if g.done:
            continue
        if g.attach_artifact_id:
            break
        if not art_ids_in_order:
            break
        if any(kw in g.text.lower() for kw in SYNTHESIS_KW):
            g.attach_artifact_id = art_ids_in_order[-1]
        break
    return Observation(goals=out_goals)
