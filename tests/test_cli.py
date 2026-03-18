"""Unit tests for the CLI entry point."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from harvester.cli import main


@pytest.mark.unit
def test_help_exits_cleanly() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "harvest" in result.output


@pytest.mark.unit
def test_harvest_dry_run(tmp_path: pytest.TempPathFactory) -> None:
    runner = CliRunner()
    config = tmp_path / "sources.yaml"
    config.write_text("sources: []\n")
    result = runner.invoke(
        main,
        ["harvest", "--config", str(config), "--output", str(tmp_path), "--dry-run"],
    )
    assert result.exit_code == 0
    assert "Dry-run mode" in result.output
