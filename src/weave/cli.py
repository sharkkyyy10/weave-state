"""Command-line interface: `weave <command>`."""

from __future__ import annotations

import typer

from weave import __version__

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Version control for LoRA adapters.")


def _version(value: bool) -> None:
    if value:
        typer.echo(f"weave {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", callback=_version, is_eager=True, help="Show version."),
) -> None:
    """Version control for LoRA adapters: commit, branch, diff, merge, bisect and blame."""
