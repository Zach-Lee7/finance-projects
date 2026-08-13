from typer.testing import CliRunner

from finance_projects.cli import app

runner = CliRunner()


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "dcf" in result.stdout
    assert "portfolio" in result.stdout
    assert "options" in result.stdout


def test_cli_options_price() -> None:
    result = runner.invoke(
        app,
        ["options", "price", "--s", "100", "--k", "100", "--r", "0.05", "--sigma", "0.2", "--t", "1"],
    )
    assert result.exit_code == 0
    assert "BS price" in result.stdout
    assert "Implied vol" in result.stdout
