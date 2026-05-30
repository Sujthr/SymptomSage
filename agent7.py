"""agent7.py — SymptomSage orchestrator with Rich terminal UI.

Medical knowledge-base RAG agent. Retrieves from 52 indexed condition
documents and synthesises answers with mandatory medical disclaimers.

Run:
    uv run agent7.py "I keep waking up around 3 AM and cannot fall back asleep."
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text
    from rich.table import Table
    from rich import box
    from rich.rule import Rule
    from rich.style import Style
    _RICH = True
except ImportError:
    _RICH = False

import action
import artifacts
import decision
import memory
import perception
from gateway import ensure_gateway
from schemas import Goal

_RETRY_CODES = ("502", "503", "500", "504")
_RETRY_DELAY = 35.0
_RETRY_MAX = 3


async def _call_with_retry(fn, *args, **kwargs):
    """Async-safe retry wrapper: uses asyncio.sleep so the MCP session stays alive."""
    last_exc: Exception | None = None
    for attempt in range(_RETRY_MAX):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if any(code in str(e) for code in _RETRY_CODES):
                last_exc = e
                if attempt < _RETRY_MAX - 1:
                    await asyncio.sleep(_RETRY_DELAY)
                    continue
            raise
    raise last_exc  # type: ignore[misc]

MCP_SERVER = Path(__file__).parent / "mcp_server.py"
MAX_ITERATIONS = 20

console = Console() if _RICH else None

BANNER = r"""
  ███████╗██╗   ██╗███╗   ███╗██████╗ ████████╗ ██████╗ ███╗   ███╗███████╗ █████╗  ██████╗ ███████╗
  ██╔════╝╚██╗ ██╔╝████╗ ████║██╔══██╗╚══██╔══╝██╔═══██╗████╗ ████║██╔════╝██╔══██╗██╔════╝ ██╔════╝
  ███████╗ ╚████╔╝ ██╔████╔██║██████╔╝   ██║   ██║   ██║██╔████╔██║███████╗███████║██║  ███╗█████╗
  ╚════██║  ╚██╔╝  ██║╚██╔╝██║██╔═══╝    ██║   ██║   ██║██║╚██╔╝██║╚════██║██╔══██║██║   ██║██╔══╝
  ███████║   ██║   ██║ ╚═╝ ██║██║        ██║   ╚██████╔╝██║ ╚═╝ ██║███████║██║  ██║╚██████╔╝███████╗
  ╚══════╝   ╚═╝   ╚═╝     ╚═╝╚═╝        ╚═╝    ╚═════╝ ╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝
"""

DISCLAIMER_NOTICE = (
    "MEDICAL DISCLAIMER: This information is for educational purposes only and does not "
    "constitute medical advice, diagnosis, or treatment. Always consult a qualified "
    "healthcare professional for personal medical concerns."
)


def _print_banner() -> None:
    if _RICH and console:
        console.print(BANNER, style="bold cyan")
        console.print(
            Panel(
                "[bold yellow]AI-Powered Medical Symptoms Knowledge Base[/bold yellow]\n"
                "[dim]52 indexed medical condition documents · FAISS vector retrieval · "
                "Gemini multi-key rotation[/dim]",
                border_style="cyan",
                padding=(0, 2),
            )
        )
        console.print(
            Panel(
                f"[bold red]⚕  {DISCLAIMER_NOTICE}[/bold red]",
                border_style="red",
                padding=(0, 1),
            )
        )
    else:
        print("=" * 80)
        print("  SYMPTOMSAGE — Medical Symptoms Knowledge Base")
        print("=" * 80)
        print(f"  {DISCLAIMER_NOTICE}")
        print("=" * 80)


def _print_run_header(run_id: str, query: str) -> None:
    if _RICH and console:
        console.print()
        console.print(Rule(f"[bold white]Run {run_id}[/bold white]", style="blue"))
        console.print(Panel(
            f"[bold white]{query}[/bold white]",
            title="[cyan]User Query[/cyan]",
            border_style="blue",
            padding=(0, 2),
        ))
    else:
        print(f"\n{'═' * 78}")
        print(f"run {run_id}  ─  query: {query}")
        print(f"{'═' * 78}")


def _print_iter_header(it: int) -> None:
    if _RICH and console:
        console.print(f"\n[dim]─── Iteration {it} {'─' * 60}[/dim]")
    else:
        print(f"\n─── iter {it} {'─' * 55}")


def _print_memory(count: int) -> None:
    if _RICH and console:
        icon = "🧠"
        console.print(f"  {icon} [blue]Memory[/blue]    {count} hits retrieved")
    else:
        print(f"[memory.read]   {count} hits")


def _print_goals(goals: list[Goal]) -> None:
    if _RICH and console:
        table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
        table.add_column("", style="dim", width=3)
        table.add_column("ID", style="dim", width=12)
        table.add_column("Goal", style="white")
        for g in goals:
            icon = "[green]✓[/green]" if g.done else "[yellow]○[/yellow]"
            attach = f" [dim]+art[/dim]" if g.attach_artifact_id else ""
            table.add_row(icon, f"[dim]{g.id}[/dim]", f"{g.text}{attach}")
        console.print(Panel(table, title="[cyan]Perception — Goals[/cyan]", border_style="cyan", padding=(0, 1)))
    else:
        for g in goals:
            flag = "✓" if g.done else "○"
            attach = f"  attach={g.attach_artifact_id}" if g.attach_artifact_id else ""
            print(f"[perception]    {flag} {g.id} — {g.text}{attach}")


def _print_decision_answer(answer: str) -> None:
    if _RICH and console:
        console.print(Panel(
            f"[white]{answer[:300]}{'...' if len(answer) > 300 else ''}[/white]",
            title="[yellow]Decision — Answer[/yellow]",
            border_style="yellow",
            padding=(0, 1),
        ))
    else:
        print(f"[decision]      ANSWER: {answer[:200]}{'...' if len(answer) > 200 else ''}")


def _print_decision_tool(name: str, args: dict) -> None:
    if _RICH and console:
        console.print(
            f"  🔧 [yellow]Decision[/yellow]   TOOL_CALL: "
            f"[bold]{name}[/bold]([dim]{json.dumps(args)[:100]}[/dim])"
        )
    else:
        print(f"[decision]      TOOL_CALL: {name}({json.dumps(args)[:120]})")


def _print_action(preview: str, art_id: str | None) -> None:
    if _RICH and console:
        art_note = f"  [dim]+artifact {art_id}[/dim]" if art_id else ""
        console.print(f"  ⚡ [green]Action[/green]     → {preview[:160]}{'...' if len(preview) > 160 else ''}{art_note}")
    else:
        print(f"[action]        → {preview[:200]}{'...' if len(preview) > 200 else ''}"
              + (f"   +{art_id}" if art_id else ""))


def _print_final(answer: str) -> None:
    if _RICH and console:
        console.print()
        console.print(Rule("[bold green]Final Answer[/bold green]", style="green"))
        console.print(Panel(
            f"[white]{answer}[/white]",
            title="[bold green]SymptomSage Response[/bold green]",
            border_style="green",
            padding=(1, 2),
        ))
        console.print(Panel(
            f"[bold red]⚕  {DISCLAIMER_NOTICE}[/bold red]",
            border_style="red",
            padding=(0, 1),
        ))
    else:
        print(f"\n{'═' * 78}")
        print(f"FINAL: {answer}")
        print(f"{'═' * 78}")
        print(f"\n{DISCLAIMER_NOTICE}\n")


def _mcp_tools_for_decision(tools) -> list[dict]:
    return [
        {
            "name": t.name,
            "description": t.description or "",
            "input_schema": t.inputSchema or {"type": "object", "properties": {}},
        }
        for t in tools
    ]


async def run(query: str) -> str:
    ensure_gateway()
    run_id = uuid.uuid4().hex[:8]

    _print_run_header(run_id, query)

    try:
        memory.remember(query, source="user_query", run_id=run_id)
    except Exception as e:
        if _RICH and console:
            console.print(f"  [dim red][memory.remember] skipped: {e}[/dim red]")
        else:
            print(f"[memory.remember] skipped: {e}")

    server_params = StdioServerParameters(command=sys.executable, args=[str(MCP_SERVER)])
    history: list[dict] = []
    prior_goals: list[Goal] = []
    final_answer: str = ""

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            tools_for_decision = _mcp_tools_for_decision(mcp_tools)
            if _RICH and console:
                console.print(
                    f"  [dim]🔌 MCP server loaded {len(mcp_tools)} tools: "
                    f"{[t.name for t in mcp_tools]}[/dim]"
                )
            else:
                print(f"[mcp] loaded {len(mcp_tools)} tools: {[t.name for t in mcp_tools]}")

            for it in range(1, MAX_ITERATIONS + 1):
                _print_iter_header(it)

                hits = memory.read(query, history)
                _print_memory(len(hits))

                obs = await _call_with_retry(perception.observe, query, hits, history, prior_goals, run_id)
                prior_goals = obs.goals
                _print_goals(obs.goals)

                if obs.all_done:
                    if _RICH and console:
                        console.print(f"  [green]All {len(obs.goals)} goals satisfied[/green]")
                    else:
                        print(f"\n[done] all {len(obs.goals)} goals satisfied")
                    break

                goal = obs.next_unfinished()
                if goal is None:
                    if _RICH and console:
                        console.print("  [dim]No unfinished goal — stopping[/dim]")
                    else:
                        print("\n[done] no unfinished goal — stopping")
                    break

                attached: list[tuple[str, bytes]] = []
                if goal.attach_artifact_id and artifacts.exists(goal.attach_artifact_id):
                    blob = artifacts.get_bytes(goal.attach_artifact_id)
                    attached.append((goal.attach_artifact_id, blob))
                    if _RICH and console:
                        console.print(f"  [dim]📎 Attaching {goal.attach_artifact_id} ({len(blob)} bytes)[/dim]")
                    else:
                        print(f"[attach]        {goal.attach_artifact_id} ({len(blob)} bytes)")

                out = await _call_with_retry(decision.next_step, goal, hits, attached, history, tools_for_decision)

                if out.is_answer:
                    _print_decision_answer(out.answer)
                    history.append({
                        "iter": it,
                        "kind": "answer",
                        "goal_id": goal.id,
                        "text": out.answer,
                    })
                    final_answer = out.answer
                    continue

                tc = out.tool_call
                _print_decision_tool(tc.name, tc.arguments)
                result_text, art_id = await action.execute(session, tc)
                preview = result_text[:200].replace("\n", " ")
                _print_action(preview, art_id)

                memory.record_outcome(
                    tool_call=tc,
                    result_text=result_text,
                    artifact_id=art_id,
                    run_id=run_id,
                    goal_id=goal.id,
                )
                history.append({
                    "iter": it,
                    "kind": "action",
                    "goal_id": goal.id,
                    "tool": tc.name,
                    "arguments": tc.arguments,
                    "result_descriptor": result_text[:300],
                    "artifact_id": art_id,
                })

    _print_final(final_answer)
    return final_answer


def main() -> None:
    _print_banner()
    query = " ".join(sys.argv[1:]) or (
        "What conditions in your knowledge base are associated with fatigue, "
        "brain fog, and difficulty concentrating?"
    )
    asyncio.run(run(query))


if __name__ == "__main__":
    main()
