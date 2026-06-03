"""
featrank.cli
────────────
Typer-powered CLI.  Entry point: `featrank` (configured in pyproject.toml).

Commands
--------
  featrank rank   <csv> --target <col>   [options]
  featrank info   <csv>
  featrank demo
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from typing_extensions import Annotated

from featrank.core import run_rank, detect_task
from featrank.display import render

#  app setup 

app = typer.Typer(
    name="featrank",
    help=(
        "[bold cyan]featrank[/bold cyan] — Feature importance ranker for tabular datasets.\n\n"
        "Loads a CSV, auto-trains a quick Random Forest ensemble, and ranks features "
        "by MDI + permutation importance. Perfect for fast EDA before real modeling."
    ),
    rich_markup_mode="rich",
    no_args_is_help=True,
    add_completion=False,
)


#rank command 

@app.command(
    name="rank",
    help="Train a quick ensemble and rank features by importance.",
)
def rank(
    csv_path: Annotated[
        Path,
        typer.Argument(help="Path to the input CSV file.", show_default=False),
    ],
    target: Annotated[
        str,
        typer.Option("--target", "-t", help="Name of the target column.", show_default=False),
    ],
    task: Annotated[
        Optional[str],
        typer.Option(
            "--task",
            help="Force task type: [cyan]clf[/cyan] (classifier) or [cyan]reg[/cyan] (regressor). "
                 "Auto-detected if omitted.",
            show_default=False,
        ),
    ] = None,
    top_n: Annotated[
        Optional[int],
        typer.Option("--top", "-n", help="Show only the top N features.", show_default=False),
    ] = None,
    drop: Annotated[
        Optional[str],
        typer.Option(
            "--drop",
            help="Comma-separated list of columns to drop before training (e.g. id,name).",
            show_default=False,
        ),
    ] = None,
    estimators: Annotated[
        int,
        typer.Option("--estimators", "-e", help="Number of trees in the forest."),
    ] = 200,
    cv_folds: Annotated[
        int,
        typer.Option("--cv", help="Number of cross-validation folds."),
    ] = 5,
    perm_repeats: Annotated[
        int,
        typer.Option("--perm-repeats", help="Permutation importance repeat count."),
    ] = 10,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for reproducibility."),
    ] = 42,
) -> None:
    # validate CSV exists
    if not csv_path.exists():
        typer.echo(f"[red]Error:[/red] File not found: {csv_path}", err=True)
        raise typer.Exit(code=1)

    # validate task option
    resolved_task = None
    if task is not None:
        if task not in ("clf", "reg"):
            typer.echo("[red]Error:[/red] --task must be 'clf' or 'reg'", err=True)
            raise typer.Exit(code=1)
        resolved_task = task  # type: ignore[assignment]

    # Parse drop columns
    drop_cols = [c.strip() for c in drop.split(",")] if drop else None

    typer.echo(f"\n  Loading [bold]{csv_path.name}[/bold]…  target=[yellow]{target}[/yellow]")

    try:
        result = run_rank(
            csv_path=str(csv_path),
            target=target,
            task=resolved_task,
            drop_cols=drop_cols,
            top_n=top_n,
            n_estimators=estimators,
            cv_folds=cv_folds,
            perm_repeats=perm_repeats,
            random_state=seed,
        )
    except ValueError as exc:
        typer.echo(f"\n[red]Error:[/red] {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo("  Training complete.\n")
    render(result)


#  info command 

@app.command(
    name="info",
    help="Show column summary for a CSV — useful before choosing a target.",
)
def info(
    csv_path: Annotated[
        Path,
        typer.Argument(help="Path to the input CSV file."),
    ],
) -> None:
    import pandas as pd
    from rich.console import Console
    from rich.table import Table
    from rich import box

    if not csv_path.exists():
        typer.echo(f"Error: File not found: {csv_path}", err=True)
        raise typer.Exit(code=1)

    df = pd.read_csv(csv_path)
    console = Console()

    console.print(
        f"\n  [bold cyan]{csv_path.name}[/bold cyan]  —  "
        f"[dim]{len(df):,} rows × {len(df.columns)} columns[/dim]\n"
    )

    table = Table(box=box.ROUNDED, border_style="dim", header_style="bold cyan")
    table.add_column("Column",   min_width=20)
    table.add_column("Dtype",    width=12)
    table.add_column("Unique",   justify="right", width=8)
    table.add_column("Nulls",    justify="right", width=8)
    table.add_column("Task hint",width=14)

    for col in df.columns:
        series = df[col]
        null_pct = series.isna().mean() * 100
        null_str = f"[red]{null_pct:.1f}%[/red]" if null_pct > 10 else (
            f"[yellow]{null_pct:.1f}%[/yellow]" if null_pct > 0 else "[dim]0%[/dim]"
        )
        hint = detect_task(series)
        hint_str = "[green]clf[/green]" if hint == "clf" else "[blue]reg[/blue]"
        table.add_row(
            col,
            str(series.dtype),
            str(series.nunique()),
            null_str,
            hint_str,
        )

    console.print(table)
    console.print()


#  demo command 

@app.command(
    name="demo",
    help="Run featrank on a built-in demo dataset (Titanic-style).",
)
def demo() -> None:
    import pandas as pd
    import numpy as np
    import tempfile, os

    typer.echo("\n  Generating demo dataset (Titanic-style, 891 rows)…")

    rng = np.random.default_rng(0)
    n = 891
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    age = rng.normal(29.7, 14.5, n).clip(1, 80)
    age[rng.choice(n, 177, replace=False)] = np.nan      # inject 20% nulls
    sibsp = rng.poisson(0.52, n)
    parch = rng.poisson(0.38, n)
    fare  = rng.exponential(32, n).clip(0, 512)
    sex   = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    embarked = rng.choice(["S", "C", "Q", None], n, p=[0.72, 0.19, 0.09, 0.0])  # no nulls here

    # build target with realistic signal
    survived_prob = (
        0.3
        + 0.25 * (sex == "female")
        + 0.15 * (pclass == 1)
        - 0.10 * (pclass == 3)
        + 0.0005 * fare
        - 0.002 * np.nan_to_num(age, nan=30)
    ).clip(0.05, 0.95)
    survived = rng.binomial(1, survived_prob)

    df = pd.DataFrame({
        "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
        "parch": parch, "fare": fare, "embarked": embarked, "survived": survived,
    })

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f, index=False)
        tmp_path = f.name

    typer.echo("  Dataset ready — running featrank rank …\n")

    try:
        result = run_rank(
            csv_path=tmp_path,
            target="survived",
            task="clf",
        )
        render(result)
    finally:
        os.unlink(tmp_path)


#  entry point

def main() -> None:
    app()


if __name__ == "__main__":
    main()
