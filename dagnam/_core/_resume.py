"""Resumable creates: an ``Idempotency-Key`` derived from the request, not minted per call.

The platform caches a create's terminal answer under its key for 24 hours and
replays it to the same key and body. A random key protects one call: a process
that dies after the platform committed asks again under a new key and gets a
second resource. A key derived from the request itself is the same in every
process, so the second ask replays the first answer.

Two things keep that from swallowing an ask that is meant:

- The key is a digest of the method, the URL and the body, so a different
  request is a different create. It is only right for a body that identifies
  its create -- one naming ids minted for this caller alone.
- The platform replays only successful answers, but an older one cached a refusal as it
  did a success, so a key that never changed would replay a refusal for a day after its
  cause was fixed (credits topped up, say). A replayed refusal therefore answers an
  *earlier* ask, and is stepped past: the next key in the sequence is either a fresh ask
  or the create an interrupted process lost. A refusal heard first-hand is the answer.
- A replayed success can name a resource that has been deleted since (the owner
  removed the orphan an interrupted run left). It is therefore confirmed by a read
  of the resource, and one that is gone is stepped past like a replayed refusal.
  Both steps read the ``Idempotency-Replayed`` header. API v2 sends none, so against it
  neither runs: an ask repeated within the 24 hours can name a resource deleted since. It
  never makes a second one.
- A replay can come back without its body, pointing at the resource it made
  (:func:`created_body` reads it back).
- The platform answers 409 while the first ask of a key is still in progress, and
  holds that marker for up to two minutes if the handler died with the process. An
  immediate rerun is not an error: it waits, under the same key, for the marker to
  clear, and then the platform either replays the finished answer or runs the ask.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from typing import Any
import uuid

from dagnam._core.exceptions import APIError, DagnamError

RESUME_ATTEMPTS = 8
"""How many replayed refusals a resumable create steps past before it asks under a random key."""
IN_PROGRESS_SECONDS = 120.0
"""How long a create waits out a 409 "in progress": the platform's marker outlives a dead handler this long."""
IN_PROGRESS_POLL = 5.0
CONFLICT = 409
NOT_FOUND = 404
SERVICE_UNAVAILABLE = 503
IN_PROGRESS_MARKER = "idempotency_in_progress"
"""The ``code`` (``error`` on older platforms) a platform that marks its "in progress" answer sends."""
IN_PROGRESS_TEXT = "A request with this Idempotency-Key is in progress"
"""The ``detail`` every platform sends for it; older ones send nothing else."""
REPLAYED = "Idempotency-Replayed"
UNAVAILABLE_MARKER = "idempotency_unavailable"
"""The ``error`` of the 503 a platform sends when it cannot promise to remember a create: nothing ran."""
UNAVAILABLE_WAIT_CAP = 60.0
"""The longest a single wait on that 503's ``Retry-After`` is honoured (the platform may ask for much more)."""


def content_key(method: str, url: str, body: Any, attempt: int) -> str:
    """The key of a resumable create: a digest of the request and of its place in line.

    ``attempt`` is how many replayed refusals were stepped past to get here.
    """
    request = f"{method} {url}\n{attempt}\n{json.dumps(body, allow_nan=False)}"
    return f"dagnam-{hashlib.sha256(request.encode('utf-8')).hexdigest()}"


def _error_body(response: Any, status: int) -> dict[str, Any] | None:
    """The JSON object a response of this status carries, else ``None``."""
    if response.status_code != status:
        return None
    try:
        body = response.json()
    except (ValueError, RecursionError):  # not JSON, or nested too deeply to read
        return None
    return body if isinstance(body, dict) else None


def idempotency_in_progress(response: Any) -> bool:
    """Whether a response is the platform's "the first ask of this key is still in progress".

    A 409 whose body carries the marker, or whose ``detail`` is exactly the text older
    platforms send -- never a looser match: any other 409 is a real conflict and is not
    waited on.
    """
    body = _error_body(response, CONFLICT)
    return body is not None and (
        body.get("code", body.get("error")) == IN_PROGRESS_MARKER
        or body.get("detail") == IN_PROGRESS_TEXT
    )


def idempotency_unavailable(response: Any) -> bool:
    """Whether a response is the 503 "idempotent creates are unavailable; nothing ran, retry".

    Only the body's marker counts: any other 503 keeps the client's ordinary backoff cap.
    """
    body = _error_body(response, SERVICE_UNAVAILABLE)
    return body is not None and body.get("code", body.get("error")) == UNAVAILABLE_MARKER


def replay_pointer(response: Any, body: dict[str, Any]) -> str | None:
    """The id a replay that dropped its body points at: its ``Location``, else ``resource_id``."""
    location = str(response.headers.get("Location") or "").rstrip("/").rsplit("/", 1)[-1]
    if location:
        return location
    found = body.get("resource_id")
    return found if isinstance(found, str) else None


def created_body(
    response: Any,
    body: dict[str, Any],
    read: Callable[[str], dict[str, Any]],
    id_key: str = "id",
) -> dict[str, Any]:
    """What a create answered with, even when the platform replayed it without the body.

    A replay whose cached body was dropped carries only a pointer to the resource it made
    (same key, the resource exists). Such an answer -- replayed, and without the resource's own
    ``id_key`` -- is read back through ``read``; any other answer is returned as it came, and
    so is a pointer-less one, which nothing can be done about here.
    """
    pointer = dropped_body_pointer(response, body, id_key)
    return body if pointer is None else read(pointer)


def dropped_body_pointer(response: Any, body: dict[str, Any], id_key: str = "id") -> str | None:
    """The id to read back for a replay that dropped its body, else ``None``."""
    if response.headers.get(REPLAYED) != "true" or id_key in body:
        return None
    return replay_pointer(response, body)


def gone(*typed: type[DagnamError]) -> Callable[[DagnamError], bool]:
    """A read's way of saying "no such thing": one of the typed not-found errors, or a plain 404."""
    return lambda exc: (
        isinstance(exc, typed) or (isinstance(exc, APIError) and exc.status_code == NOT_FOUND)
    )


def confirmed_by[R](
    read: Callable[[str], object],
    missing: Callable[[DagnamError], bool],
    id_key: str = "id",
) -> Callable[[Any], bool]:
    """A ``confirm`` for :func:`resume_create`: read back what a replayed create answered with.

    A replay that dropped its body names its resource through its pointer
    (:func:`replay_pointer`), which is read the same way. ``True`` when the resource is
    there -- or the answer names none, which a read cannot settle. ``False`` only when the
    read says it is gone (``missing``): the replay answers a resource deleted since, and the
    create steps to its next key. Any other failure of the read is raised: a platform that
    cannot be asked proves nothing, and trusting the replay blind is what this exists to stop.
    """

    def confirm(response: Any) -> bool:
        body = response.json()
        if not isinstance(body, dict):
            return True
        item_id = body.get(id_key)
        if id_key not in body and response.headers.get(REPLAYED) == "true":
            item_id = replay_pointer(response, body)
        if not isinstance(item_id, str):
            return True
        try:
            read(item_id)
        except DagnamError as exc:
            if missing(exc):
                return False
            raise
        return True

    return confirm


def resume_create[T](
    send: Callable[[str], T],
    seen: Callable[[], tuple[bool, bool]],
    method: str,
    url: str,
    body: Any,
    *,
    sleep: Callable[[float], None],
    confirm: Callable[[T], bool] | None = None,
) -> T:
    """Send a create under its own keys in order, stepping past the answers that are not this ask's.

    ``send(key)`` issues the request and raises what the platform refused it
    with; ``seen()`` says whether that last answer came from the replay cache and
    whether it was an "in progress" one (:func:`idempotency_in_progress`). A replayed refusal, or a replayed success that
    ``confirm`` says names something gone, moves to the next key. A 409 waits
    (``sleep``) up to :data:`IN_PROGRESS_SECONDS` and asks again under the same
    key. Past :data:`RESUME_ATTEMPTS` the ask goes out under a random key, so it
    can never be stuck behind its own history.
    """
    attempt, waited = 0, 0.0
    while attempt < RESUME_ATTEMPTS:
        try:
            result = send(content_key(method, url, body, attempt))
        except DagnamError as exc:
            replayed, in_progress = seen()
            if replayed:
                attempt += 1
            elif in_progress and waited < IN_PROGRESS_SECONDS:
                sleep(IN_PROGRESS_POLL)
                waited += IN_PROGRESS_POLL
            else:
                # "In progress" was a send that may be carried out, whatever refuses this one.
                exc.after_unanswered = exc.after_unanswered or waited > 0
                raise
            continue
        if confirm is not None and seen()[0] and not confirm(result):
            attempt += 1
            continue
        return result
    return send(str(uuid.uuid4()))


__all__ = [
    "IN_PROGRESS_MARKER",
    "IN_PROGRESS_POLL",
    "IN_PROGRESS_SECONDS",
    "IN_PROGRESS_TEXT",
    "RESUME_ATTEMPTS",
    "UNAVAILABLE_MARKER",
    "UNAVAILABLE_WAIT_CAP",
    "confirmed_by",
    "content_key",
    "created_body",
    "dropped_body_pointer",
    "gone",
    "idempotency_in_progress",
    "idempotency_unavailable",
    "replay_pointer",
    "resume_create",
]
