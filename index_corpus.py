"""index_corpus.py — Index all .md files in sandbox/conditions/ into FAISS.

Run once before querying:
    uv run index_corpus.py

Reads every .md file, chunks with 400-word sliding window / 80-word overlap,
embeds via LLMGatewayV7, stores in FAISS. State persists across agent runs.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

# ── Logging ────────────────────────────────────────────────────────────────────

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_PATH = LOG_DIR / "index_corpus.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_PATH), encoding="utf-8"),
    ],
)
logger = logging.getLogger("symptomsage.indexer")

sys.path.insert(0, str(Path(__file__).parent))

from gateway import ensure_gateway  # noqa: E402
import memory  # noqa: E402

CORPUS_DIR = Path(__file__).parent / "sandbox" / "conditions"
CHUNK_SIZE = 400
OVERLAP = 80


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    stride = max(1, size - overlap)
    i = 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += stride
    return chunks


def _keywords_for(stem: str) -> list[str]:
    """Extract search keywords from a filename stem like 'condition_type2_diabetes'."""
    parts = stem.replace("_", " ").split()
    return [p.lower() for p in parts if len(p) > 2]


def index_file(md_path: Path, run_id: str) -> int:
    try:
        text = md_path.read_text(encoding="utf-8")
    except OSError as e:
        logger.error(f"Cannot read {md_path.name}: {e}")
        return 0

    if not text.strip():
        logger.warning(f"Empty file skipped: {md_path.name}")
        return 0

    chunks = chunk_text(text)
    source = f"corpus:{md_path.name}"
    keywords = _keywords_for(md_path.stem)
    indexed = 0

    for i, chunk in enumerate(chunks):
        preview = chunk[:120].replace("\n", " ")
        descriptor = f"[{source} chunk {i+1}/{len(chunks)}] {preview}"
        try:
            memory.add_fact(
                descriptor=descriptor,
                value={
                    "chunk": chunk,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "source": source,
                    "filename": md_path.name,
                },
                keywords=keywords + [f"chunk_{i+1}"],
                source=source,
                run_id=run_id,
            )
            indexed += 1
        except Exception as e:
            logger.error(f"Failed chunk {i+1}/{len(chunks)} of {md_path.name}: {e!r}")

    return indexed


def main() -> int:
    try:
        from rich.console import Console
        from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
        from rich.panel import Panel
        from rich.table import Table
        from rich import box
        _RICH = True
        console = Console()
    except ImportError:
        _RICH = False
        console = None

    if _RICH and console:
        console.print(Panel(
            "[bold cyan]SymptomSage Corpus Indexer[/bold cyan]\n"
            "[dim]52 medical documents -> FAISS vector index[/dim]",
            border_style="cyan",
        ))
    else:
        logger.info("=" * 60)
        logger.info("SymptomSage corpus indexer starting")
        logger.info("=" * 60)

    try:
        ensure_gateway()
        logger.info("LLMGatewayV7 is up and accepting requests")
        if _RICH and console:
            console.print("[green]✓ LLMGatewayV7 is up[/green]")
    except RuntimeError as e:
        logger.error(f"Gateway not available: {e}")
        logger.warning(
            "Continuing without gateway — items stored WITHOUT embeddings.\n"
            "Vector search will be empty; keyword fallback only.\n"
            "Start LLMGatewayV7 and re-run for full vector search."
        )

    if not CORPUS_DIR.exists():
        logger.error(f"Corpus directory not found: {CORPUS_DIR}")
        logger.error("Create sandbox/conditions/ and populate with .md files first.")
        return 1

    md_files = sorted(CORPUS_DIR.glob("*.md"))
    if not md_files:
        logger.error(f"No .md files found in {CORPUS_DIR}")
        return 1

    logger.info(f"Found {len(md_files)} corpus files in {CORPUS_DIR}")

    conditions = [f for f in md_files if f.name.startswith("condition_")]
    clusters = [f for f in md_files if f.name.startswith("symptom_cluster_")]
    drug_classes = [f for f in md_files if f.name.startswith("drug_class_")]
    other = [
        f for f in md_files
        if not any(f.name.startswith(p) for p in ("condition_", "symptom_cluster_", "drug_class_"))
    ]

    logger.info(
        f"Corpus breakdown: {len(conditions)} conditions, "
        f"{len(clusters)} symptom clusters, {len(drug_classes)} drug classes"
        + (f", {len(other)} other" if other else "")
    )

    run_id = f"corpus-index-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    logger.info(f"Run ID: {run_id}")

    total_chunks = 0
    failed_files: list[str] = []

    if _RICH and console:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("[cyan]Indexing corpus...", total=len(md_files))
            for i, md_path in enumerate(md_files, 1):
                progress.update(task, description=f"[cyan]{md_path.name[:50]}")
                n = index_file(md_path, run_id)
                if n > 0:
                    logger.info(f"[{i:02d}/{len(md_files)}] {md_path.name} → {n} chunks")
                    total_chunks += n
                else:
                    logger.warning(f"[{i:02d}/{len(md_files)}] {md_path.name} → 0 chunks")
                    failed_files.append(md_path.name)
                progress.advance(task)
    else:
        for i, md_path in enumerate(md_files, 1):
            logger.info(f"[{i:02d}/{len(md_files)}] {md_path.name}")
            n = index_file(md_path, run_id)
            if n > 0:
                logger.info(f"        → {n} chunks indexed")
                total_chunks += n
            else:
                logger.warning(f"        → 0 chunks (file skipped or empty)")
                failed_files.append(md_path.name)

    logger.info("=" * 60)
    logger.info("Corpus indexing complete!")
    logger.info(f"  Files processed : {len(md_files)}")
    logger.info(f"  Total chunks indexed: {total_chunks}")
    if failed_files:
        logger.warning(f"  Skipped files: {failed_files}")
    logger.info("=" * 60)

    if _RICH and console:
        table = Table(box=box.SIMPLE, show_header=True)
        table.add_column("Metric", style="bold")
        table.add_column("Value", style="cyan")
        table.add_row("Files processed", str(len(md_files)))
        table.add_row("Conditions indexed", str(len(conditions)))
        table.add_row("Symptom clusters", str(len(clusters)))
        table.add_row("Drug classes", str(len(drug_classes)))
        table.add_row("Total chunks", f"[bold green]{total_chunks}[/bold green]")
        table.add_row("Failed files", str(len(failed_files)) if failed_files else "[green]0[/green]")
        console.print(Panel(table, title="[bold]Indexing Summary[/bold]", border_style="green"))
        console.print(
            "\n[bold green]✓ Index complete![/bold green] "
            "Run queries via: [cyan]uv run agent7.py \"<your question>\"[/cyan]"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
