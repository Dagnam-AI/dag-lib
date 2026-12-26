"""``dagnam convert-to-safetensors``: arguments and output; the conversion is tested beside it."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from tests.typing_helpers import PytestMonkeyPatch, StrCapture


@pytest.fixture
def calls(monkeypatch: PytestMonkeyPatch) -> list[tuple[str, str | None, bool]]:
    seen: list[tuple[str, str | None, bool]] = []

    def convert(src: str, dest: str | None, *, overwrite: bool) -> tuple[Path, int]:
        seen.append((src, dest, overwrite))
        return Path(dest or "model.safetensors"), 2

    monkeypatch.setattr("dagnam.resources.convert.convert_checkpoint", convert)
    return seen


def test_prints_the_destination(
    run_cli: Callable[[list[str]], int],
    calls: list[tuple[str, str | None, bool]],
    capsys: StrCapture,
) -> None:
    assert run_cli(["convert-to-safetensors", "model.pt"]) == 0

    assert calls == [("model.pt", None, False)]
    assert capsys.readouterr().out == "Wrote 2 tensors to model.safetensors\n"


def test_json_output(
    run_cli: Callable[[list[str]], int],
    calls: list[tuple[str, str | None, bool]],
    capsys: StrCapture,
) -> None:
    argv = ["convert-to-safetensors", "model.pt", "--out", "w.safetensors", "--overwrite", "--json"]

    assert run_cli(argv) == 0

    assert calls == [("model.pt", "w.safetensors", True)]
    assert json.loads(capsys.readouterr().out) == {
        "source": "model.pt",
        "destination": "w.safetensors",
        "tensors": 2,
    }


def test_a_refused_format_exits_1_with_the_reason(
    run_cli: Callable[[list[str]], int], capsys: StrCapture
) -> None:
    with pytest.raises(SystemExit) as stopped:
        run_cli(["convert-to-safetensors", "model.pkl"])

    assert stopped.value.code == 1
    assert ".pt, .pth, .bin or .ckpt" in capsys.readouterr().err
