"""
featrank.display
────────────────
Rich-powered terminal output.  Falls back to plain text if rich is not installed.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from featrank.core import RankResult

# try importing rich; graceful fallback 
try:
    from rich.console import Console
    from rich.table import Table
    from rich import box
    from rich.text import Text
    from rich.panel import Panel
    from rich.columns import Columns
    from rich.rule import Rule
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


#  colour helpers 

def _score_colour(score: float, max_score: float) -> str:
    """Map normalised score to a terminal colour name."""
    ratio = score / max_score if max_score > 0 else 0
    if ratio >= 0.6:
        return "bold green"
    if ratio >= 0.3:
        return "yellow"
    return "dim"


def _bar(score: float, max_score: float, width: int = 18) -> str:
    """ASCII progress bar."""
    ratio = score / max_score if max_score > 0 else 0
    filled = round(ratio * width)
    return "█" * filled + "░" * (width - filled)


# rich renderer 

def _render_rich(result: "RankResult") -> None:
    console = Console()

    task_label = "Classifier 🎯" if result.task == "clf" else "Regressor 📈"
    metric_label = result.cv_metric.upper()

    # header panel
    header = (
        f"[bold cyan]featrank[/bold cyan]  ·  "
        f"target: [bold yellow]{result.target}[/bold yellow]  ·  "
        f"task: [bold magenta]{task_label}[/bold magenta]\n"
        f"[dim]{result.n_samples:,} samples  ·  {result.n_features} features[/dim]"
    )
    console.print(Panel(header, border_style="cyan", padding=(0, 2)))
    console.print()

    max_mdi = result.features[0].mdi_score if result.features else 1.0

    # main table
    table = Table(
        box=box.ROUNDED,
        border_style="dim",
        header_style="bold cyan",
        show_lines=False,
        pad_edge=True,
    )
    table.add_column("Rank",      justify="center", style="bold", width=6)
    table.add_column("Feature",   justify="left",   min_width=18)
    table.add_column("Bar",       justify="left",   width=20, no_wrap=True)
    table.add_column("MDI Score", justify="right",  width=10)
    table.add_column("Perm Score",justify="right",  width=11)
    table.add_column("± Std Dev", justify="right",  width=10)
    table.add_column("Nulls",     justify="right",  width=8)

    for feat in result.features:
        colour = _score_colour(feat.mdi_score, max_mdi)
        bar_str = _bar(feat.mdi_score, max_mdi)

        null_str = f"[red]{feat.null_pct:.1f}%[/red]" if feat.null_pct > 10 else (
            f"[yellow]{feat.null_pct:.1f}%[/yellow]" if feat.null_pct > 0 else "[dim]—[/dim]"
        )

        table.add_row(
            f"[dim]#{feat.rank}[/dim]",
            f"[{colour}]{feat.name}[/{colour}]",
            f"[{colour}]{bar_str}[/{colour}]",
            f"[{colour}]{feat.mdi_score:.4f}[/{colour}]",
            f"{feat.perm_score:.4f}",
            f"[dim]±{feat.perm_std:.4f}[/dim]",
            null_str,
        )

    console.print(table)
    console.print()

    # Score footer
    score_colour = "green" if result.cv_score >= 0.8 else (
        "yellow" if result.cv_score >= 0.6 else "red"
    )
    console.print(
        f"  [bold]CV {metric_label}:[/bold] "
        f"[{score_colour}]{result.cv_score:.4f}[/{score_colour}]  "
        f"[dim](5-fold cross-validation)[/dim]"
    )

    # Warnings
    if result.warnings:
        console.print()
        console.rule("[yellow]⚠  Notices[/yellow]", style="yellow dim")
        for w in result.warnings:
            console.print(f"  [yellow]⚠[/yellow]  [dim]{w}[/dim]")

    console.print()


# plain-text fallback 

def _render_plain(result: "RankResult") -> None:
    task_label = "Classifier" if result.task == "clf" else "Regressor"
    sep = "─" * 72

    print(sep)
    print(f"  featrank  ·  target: {result.target}  ·  task: {task_label}")
    print(f"  {result.n_samples:,} samples  ·  {result.n_features} features")
    print(sep)
    print()

    # Column header
    hdr = f"{'Rank':>4}  {'Feature':<22}  {'Bar':<18}  {'MDI':>8}  {'Perm':>8}  {'±Std':>8}  {'Nulls':>6}"
    print(hdr)
    print("─" * len(hdr))

    max_mdi = result.features[0].mdi_score if result.features else 1.0

    for feat in result.features:
        bar_str = _bar(feat.mdi_score, max_mdi)
        null_str = f"{feat.null_pct:.1f}%" if feat.null_pct > 0 else "—"
        print(
            f"  #{feat.rank:<3}  {feat.name:<22}  {bar_str:<18}  "
            f"{feat.mdi_score:>8.4f}  {feat.perm_score:>8.4f}  "
            f"±{feat.perm_std:>7.4f}  {null_str:>6}"
        )

    print()
    print(f"  CV {result.cv_metric.upper()}: {result.cv_score:.4f}  (5-fold cross-validation)")

    if result.warnings:
        print()
        print("  Notices:")
        for w in result.warnings:
            print(f"  ⚠  {w}")

    print()


# public 

def render(result: "RankResult") -> None:
    if HAS_RICH:
        _render_rich(result)
    else:
        _render_plain(result)
