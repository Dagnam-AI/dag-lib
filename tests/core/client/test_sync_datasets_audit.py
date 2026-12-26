"""Undocumented audit filters cannot silently broaden a query."""

from inspect import signature

from dagnam._core.client import DagnamClient


def test_no_unsupported_audit_fields() -> None:
    assert "audit_id" not in signature(DagnamClient.list_datasets).parameters
    assert "audit_id" not in signature(DagnamClient.upload_dataset).parameters
