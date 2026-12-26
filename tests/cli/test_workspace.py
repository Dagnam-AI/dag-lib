import json
from unittest.mock import patch

import pytest
from tests.typing_helpers import CliRunner, StrCapture


@pytest.mark.parametrize(
    ("args", "method"),
    [
        (["workspace", "list"], "workspaces"),
        (["plans"], "plans"),
        (["usage", "--history"], "credit_history"),
    ],
)
def test_pages(args: list[str], method: str, run_cli: CliRunner, capsys: StrCapture) -> None:
    page = {"items": [{"name": "Example"}], "next_cursor": None}
    with patch("dagnam.account." + method, return_value=page):
        assert run_cli([*args, "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == page
        assert run_cli(args) == 0
        assert "Example" in capsys.readouterr().out
