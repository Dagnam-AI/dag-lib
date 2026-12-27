"""What an error says about a request the platform may have carried out."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import uuid

from dagnam._core._resume import IN_PROGRESS_TEXT
from dagnam._core.exceptions import APIError, DagnamError


def create_may_stand(exc: APIError) -> bool:
    """Whether a create's error leaves open that the deployment exists.

    Only a refusal closes it, and "a request with this key is in progress" is not one. A refusal
    of a later send says nothing about an earlier one that had no answer.
    """
    in_progress = exc.code == "idempotency_in_progress" or exc.message == IN_PROGRESS_TEXT
    return exc.after_unanswered or in_progress or not 400 <= exc.status_code < 500


def _may_stand_sentence(made: str, key: str) -> str:
    return (
        f"The {made} may have been created: run the same command again with idempotency key {key}"
        " within 24 hours to get it instead of making a second one."
    )


def unanswered_create(exc: APIError, key: str, made: str = "deployment") -> APIError:
    """``exc`` from a create with no usable answer, naming the key that replays it."""
    if not create_may_stand(exc):
        return exc  # the platform refused it: nothing was made
    error = APIError(
        exc.status_code,
        f"{exc.message} {_may_stand_sentence(made, key)}",
        code=exc.code,
        request_id=exc.request_id,
    )
    error.after_unanswered = exc.after_unanswered  # a caller reads it to keep its record
    return error


@contextmanager
def keyed_run(given: str | None) -> Generator[str]:
    """The key to start a paid run with; whatever ends the call, the error names it.

    Not after a plain refusal: nothing was started.
    """
    key = given or str(uuid.uuid4())
    try:
        yield key
    except APIError as exc:
        raise unanswered_create(exc, key, "run") from exc
    except DagnamError as exc:  # a 401 or 404 after a lost try says nothing about that try
        note_if_may_stand(exc, _may_stand_sentence("run", key))
        raise
    except BaseException as exc:  # Ctrl+C or a cancelled task: the request may be out
        exc.add_note(_may_stand_sentence("run", key))
        raise


def note_if_may_stand(exc: DagnamError, note: str) -> None:
    """Add ``note`` to ``exc`` when the platform may have done what was asked."""
    stands = create_may_stand(exc) if isinstance(exc, APIError) else exc.after_unanswered
    if stands:
        exc.add_note(note)


def note_unconfirmed_switch(exc: DagnamError, deployment_id: str) -> None:
    """Note on ``exc`` that a switch to or from shared serving may have been made, when it may."""
    note_if_may_stand(
        exc,
        "The switch may have been made. Before trying again, read serving_mode,"
        " serving_switching and serving_leaving of the deployment"
        f" (dagnam deployments get {deployment_id}).",
    )


def note_unconfirmed_rotation(exc: DagnamError, deployment_id: str) -> None:
    """Note on ``exc`` that the key may have been replaced, when it may."""
    note_if_may_stand(
        exc,
        "The key may already have been replaced, and only one previous key is kept, so"
        " rotating again can end the key your apps use at once. Check key_prefix first"
        f" (dagnam deployments get {deployment_id}).",
    )
