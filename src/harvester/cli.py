"""CLI entry point for the Vector-Enabled Web Harvester."""

from __future__ import annotations

import click


@click.group()
@click.version_option()
def main() -> None:
    """Vector-Enabled Web Harvester — MiroFish data acquisition pipeline."""


@main.command()
@click.option(
    "--config",
    default="config/sources.yaml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to source configuration YAML.",
)
@click.option(
    "--output",
    default="output/",
    show_default=True,
    type=click.Path(file_okay=False),
    help="Directory for JSONL seed data output.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Validate config and sources without writing output.",
)
def harvest(config: str, output: str, dry_run: bool) -> None:
    """Scrape, parse, embed, and serialize RAG seed data."""
    click.echo(f"Loading sources from: {config}")
    click.echo(f"Output directory:     {output}")
    if dry_run:
        click.echo("Dry-run mode — no files will be written.")
    # Phase 1+ will wire actual pipeline here
    click.echo("Pipeline not yet implemented — scaffold complete.")
