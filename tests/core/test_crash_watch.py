from __future__ import annotations

import sys

import pytest

from dagnam._core.crash_watch import watch


@pytest.mark.parametrize(("prompt", "crashed"), [(False, True), (True, False)])
def test_an_uncaught_exception_counts_unless_at_a_prompt(
    prompt: bool, crashed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[BaseException] = []
    monkeypatch.setattr("sys.excepthook", lambda _kind, error, _trace: seen.append(error))
    if prompt:
        monkeypatch.setattr("sys.ps1", ">>> ", raising=False)
    else:
        monkeypatch.delattr("sys.ps1", raising=False)

    answer = watch()
    assert not answer()
    error = ValueError("boom")
    sys.excepthook(ValueError, error, None)

    assert answer() is crashed
    assert seen == [error]  # the hook that was there still runs
