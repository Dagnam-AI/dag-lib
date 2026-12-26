from __future__ import annotations

import sys

import pytest

from dagnam._core.crash_watch import watch


@pytest.mark.parametrize(
    ("prompt", "uncaught", "crashed"),
    [(False, True, True), (True, True, False), (False, False, False)],
    ids=["script", "prompt", "called-by-hand"],
)
def test_only_an_uncaught_exception_outside_a_prompt_counts(
    prompt: bool, uncaught: bool, crashed: bool, monkeypatch: pytest.MonkeyPatch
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
    # The interpreter records what it is about to hand the hook; a call by hand records nothing.
    monkeypatch.setattr("sys.last_value", error if uncaught else None, raising=False)
    sys.excepthook(ValueError, error, None)

    assert answer() is crashed
    assert seen == [error]  # the hook that was there still runs
