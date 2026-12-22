"""Credential and configuration writes share the same atomic writer."""

from unittest.mock import patch

import pytest

from dagnam._core import config


def test_interrupted_config_replace_preserves_existing_file() -> None:
    config.save_config({"api_key": "legacy"})
    with patch("os.replace", side_effect=OSError), pytest.raises(OSError):
        config.save_config({"api_url": "https://api.test"})
    assert config.load_config() == {"api_key": "legacy"}


def test_windows_config_uses_replace_without_chmod() -> None:
    with patch.object(config.sys, "platform", "win32"), patch("os.chmod") as chmod:
        config.save_config({"api_url": "https://api.test"})
    chmod.assert_not_called()
    assert config.load_config() == {"api_url": "https://api.test"}
