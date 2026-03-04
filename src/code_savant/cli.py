"""CLI entry point for code-savant."""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

console = Console()


@click.group()
@click.version_option(package_name="code-savant")
def cli() -> None:
    """code-savant: Inject codebase knowledge into LLMs via NeuralDB."""


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("repo", type=click.Path(exists=True, file_okay=False))
@click.option("-o", "--output", default="facts.json", help="Output facts file.")
@click.option(
    "--project-name",
    default=None,
    help="Project name (defaults to repo directory name).",
)
@click.option(
    "--include-private/--no-include-private",
    default=False,
    help="Include private (underscore-prefixed) symbols.",
)
def extract(
    repo: str, output: str, project_name: str | None, include_private: bool
) -> None:
    """Extract structured facts from a Python codebase."""
    from .extract.extractor import Extractor
    from .config import ExtractConfig

    repo_path = Path(repo).resolve()
    name = project_name or repo_path.name

    cfg = ExtractConfig(project_name=name, include_private=include_private)
    extractor = Extractor(repo_path, cfg)
    facts = extractor.run()

    out_path = Path(output)
    out_data = {
        "project": name,
        "source": str(repo_path),
        "num_facts": len(facts),
        "facts": [f.to_dict() for f in facts],
    }
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    console.print(f"[green]Extracted {len(facts)} facts -> {out_path}[/green]")

    table = Table(title="Fact Summary")
    table.add_column("Category")
    table.add_column("Count", justify="right")
    from collections import Counter

    counts = Counter(f.category.value for f in facts)
    for cat, n in sorted(counts.items()):
        table.add_row(cat, str(n))
    console.print(table)


# ---------------------------------------------------------------------------
# edit
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--facts", required=True, type=click.Path(exists=True), help="Path to facts.json."
)
@click.option("-o", "--output", required=True, help="Output directory for database files.")
@click.option(
    "--model",
    default="Qwen/Qwen2.5-Coder-7B-Instruct",
    help="Base model name or path.",
)
@click.option("--target-layer", default=17, type=int, help="MLP layer for key extraction.")
@click.option("--gamma", default=0.3, type=float, help="Cosine similarity threshold.")
@click.option("--grad-steps", default=25, type=int, help="Gradient steps for v_hat optimisation.")
@click.option("--device", default=0, type=int, help="CUDA device index.")
def edit(
    facts: str,
    output: str,
    model: str,
    target_layer: int,
    gamma: float,
    grad_steps: int,
    device: int,
) -> None:
    """Build a NeuralDB knowledge database from extracted facts."""
    from .edit.editor import NeuralDBEditor
    from .edit.database import save_database
    from .extract.types import CodeFact

    facts_path = Path(facts)
    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(facts_path.read_text(encoding="utf-8"))
    code_facts = [CodeFact.from_dict(f) for f in data["facts"]]
    project_name = data.get("project", "unknown")

    console.print(f"[bold]Building NeuralDB from {len(code_facts)} facts...[/bold]")

    editor = NeuralDBEditor(
        model_name=model,
        device=device,
        target_layer=target_layer,
        gamma=gamma,
        grad_steps=grad_steps,
    )
    K, R, meta = editor.build_database(code_facts)

    save_database(
        K=K,
        R=R,
        metadata=meta,
        out_dir=out_dir,
        project_name=project_name,
        facts_path=facts_path,
    )
    console.print(f"[green]Database saved -> {out_dir}[/green]")


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


@cli.command()
@click.option(
    "--model",
    default="Qwen/Qwen2.5-Coder-7B-Instruct",
    help="Base model name or path.",
)
@click.option("--database", default=None, help="Database directory to load on startup.")
@click.option("--host", default="0.0.0.0", help="Bind host.")
@click.option("--port", default=8000, type=int, help="Bind port.")
def serve(model: str, database: str | None, host: str, port: int) -> None:
    """Start the inference server with an optional NeuralDB loaded."""
    from .serve.server import create_app

    import uvicorn

    app = create_app(model_name=model, database_dir=database)
    console.print(
        f"[bold green]Serving on {host}:{port}[/bold green]  model={model}  database={database}"
    )
    uvicorn.run(app, host=host, port=port)


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------


@cli.command()
@click.argument("question")
@click.option(
    "--server", default="http://localhost:8000", help="Remote server URL."
)
@click.option("--max-tokens", default=256, type=int, help="Max generation tokens.")
def ask(question: str, server: str, max_tokens: int) -> None:
    """Ask a question to the edited model on the remote server."""
    from .client.remote import RemoteClient

    client = RemoteClient(server)
    resp = client.ask(question, max_tokens=max_tokens)
    console.print(resp)
