"""The platform's deployment operations: what an accepted pause, resume, capacity change or delete became."""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from typing import override

from dagnam._core.client import DagnamClient
from dagnam._core.exceptions import DagnamError
from dagnam._core.lro import LongRunningOperation
from dagnam._types import JsonMapping, JsonObject, ensure_json_object


class DeploymentOperation(LongRunningOperation):
    """Polls one operation; ``result()`` is what ``finish`` reads once it has succeeded."""

    def __init__(
        self,
        *,
        poll: Callable[[], JsonMapping],
        finish: Callable[[], JsonMapping] | None,
        name: str,
        initial: JsonMapping,
    ) -> None:
        super().__init__(poll=poll, success_states={"succeeded"}, name=name, initial=initial)
        self._finish = finish
        self._finished: JsonMapping | None = None

    @override
    def result(self) -> JsonMapping:
        """The deployment as it is after the operation; for a delete, the finished operation."""
        operation = super().result()
        if self._finish is None:
            return operation
        if self._finished is None:
            self._finished = self._finish()
        return self._finished


def accepted(client: DagnamClient, deployment_id: str, body: JsonObject) -> DeploymentOperation:
    """The operation an accepted request answered with (alone, or beside the deployment)."""
    operation = ensure_json_object(body.get("operation", body))
    operation_id = str(operation["id"])
    deleting = operation.get("kind") == "delete"

    def poll() -> JsonObject:
        current = client.get_deployment_operation(deployment_id, operation_id)
        if current.get("status") == "failed":
            # The operation carries no reason; the deployment does, when it can still be read.
            with contextlib.suppress(DagnamError):
                reason = client.get_deployment(deployment_id).get("error_message")
                current = {**current, "error_message": reason}
        return current

    return DeploymentOperation(
        poll=poll,
        finish=None if deleting else lambda: client.get_deployment(deployment_id),
        name=f"deployments.{operation.get('kind')}({deployment_id})",
        initial=operation,
    )


__all__ = ["DeploymentOperation", "accepted"]
