"""Replay the holdout through a served candidate, and pick the frontier's winner.

``replay_holdout`` speaks the platform's OpenAI-compatible route with the
deployment-scoped key: ``model``, ``messages`` and nothing else, because the
route refuses generation parameters rather than ignoring them. Latency is the
client's own clock over the successful calls. The one rule of the report --
``frontier``: the cheapest candidate whose agreement *lower bound* clears the
floor -- is the contract's, re-exported here so the SDK and the platform pick
the same winner from the same points.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import contextlib
from dataclasses import dataclass
import math
import threading
import time
from typing import Any
import warnings

from dagnam_contracts.audit.verdict import CandidateResult, Winner, frontier
import requests
from requests.adapters import HTTPAdapter

from dagnam._core._retry import parse_retry_after
from dagnam._core.client.base import DEFAULT_PREDICT_TIMEOUT, DEFAULT_TIMEOUT
from dagnam._core.client.base_stream import NOTHING_STARTED
from dagnam._core.exceptions import DagnamError, InsufficientCreditsError
from dagnam._types import JsonValue
from dagnam.audit.steps import Answer

CHAT_TIMEOUT_SECONDS = float(DEFAULT_PREDICT_TIMEOUT)
"""Per-call ceiling, past the platform's cold-start hold and read: a call given up is still billed."""
RATE_LIMIT_RETRIES = 8
"""Attempts one replay call gets; a transient refusal is not the candidate's failure.

It bounds both kinds in ``TRANSIENT_STATUSES``: the gateway's rate limit, and the
replica not being warm yet.

Their doubling waits span 127 s, so a call that never sees a ``Retry-After``
still outlasts a per-minute window before it is called a failure.
"""
RATE_LIMIT_SLEEP_SECONDS = 1.0
"""First wait after a 429 that names no usable ``Retry-After``; each further refusal doubles it.

A gateway that refuses without saying for how long tells the client nothing, so
the client must widen the gap itself: 1, 2, 4, 8, 16, 32, 64 seconds. A flat
wait would fit every attempt inside the one window that is already exhausted.
"""
RATE_LIMIT_SLEEP_MAX_SECONDS = 65.0
"""Cap on any single wait, honored or computed: one full per-minute window, and a little slack."""
TRANSIENT_STATUSES = NOTHING_STARTED
"""Statuses that prove the call never reached the candidate, so the same request is sent again.

A 429 is the gateway's rate limit and a 503 a replica still warming up. Neither is the
candidate's answer, so neither is counted against it. Every other status fails its call at
once, a 502 or 504 included: the gateway also answers so after the candidate has run, and
sending the call again would bill it twice.
"""
SLOW_REFUSAL_SECONDS = 60.0
"""A 503 that took longer than this spent a whole cold start, not a moment's refusal.

The platform holds a call for minutes while the endpoint starts, so such a call is sent once
more and no further: the second one ends the replay (:class:`EndpointNotStartedError`).
"""
OUT_OF_CREDITS_STATUS = 402
"""The route's refusal of an owner whose balance is empty -- read by status alone.

Like a ``TRANSIENT_STATUSES`` reply it is not the candidate's answer, but waiting
does not cure it: the replay stops (see :func:`replay_holdout`).
"""


class EndpointNotStartedError(DagnamError):
    """The served candidate did not start in two long holds; nothing is scored."""


@dataclass(frozen=True, slots=True)
class Endpoint:
    """A served candidate: the API root, the deployment id (the ``model``), its key."""

    base_url: str
    model: str
    api_key: str


@dataclass(frozen=True, slots=True)
class Latency:
    """Client-side percentiles over the successful calls; ``None`` when none succeeded."""

    p50_ms: float | None
    p95_ms: float | None
    calls: int
    errors: int

    def to_json(self) -> dict[str, JsonValue]:
        """The ``latency`` object the state and the report carry."""
        return {"p50": self.p50_ms, "p95": self.p95_ms, "calls": self.calls, "errors": self.errors}


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile of ``values`` (``q`` in 0..1); ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))]


def _completion(
    session: requests.Session,
    endpoint: Endpoint,
    messages: JsonValue,
    timeout: float,
    stop: threading.Event,
) -> Answer | None:
    """The answer, and the milliseconds the round trip that produced it took.

    A 402 sets ``stop`` and raises :class:`InsufficientCreditsError`: the
    account, not the candidate, could not pay for the call. ``None`` means the
    call was never (or no longer) sent because ``stop`` was already set.

    A ``TRANSIENT_STATUSES`` reply refuses the *replay* -- the gateway's rate
    limit, or a replica still warming -- rather than
    reporting the candidate failing it, so the same request is retried after the
    ``Retry-After`` the refusal names -- or, when it names none, after a doubling
    backoff; only an exhausted attempt budget is an error. The reported time is
    that one successful attempt's -- the waits are nobody's latency.

    A 503 that arrives after ``SLOW_REFUSAL_SECONDS`` is retried once; a second one sets
    ``stop`` and raises :class:`EndpointNotStartedError`.
    """
    slow_refusals = 0
    for attempt in range(RATE_LIMIT_RETRIES):
        if stop.is_set():
            return None
        started = time.perf_counter()
        try:
            response = session.post(
                f"{endpoint.base_url}/v1/chat/completions",
                json={"model": endpoint.model, "messages": messages},
                headers={"Authorization": f"Bearer {endpoint.api_key}"},
                timeout=(DEFAULT_TIMEOUT, timeout),  # connecting never waits out a hold
            )
            if response.status_code == OUT_OF_CREDITS_STATUS:
                stop.set()
                # ``required_credits`` is the least a call needs: one -- the body is not read.
                raise InsufficientCreditsError(
                    "the account has no credits left for the replay", required_credits=1
                )
            if response.status_code == 503 and time.perf_counter() - started > SLOW_REFUSAL_SECONDS:
                slow_refusals += 1
                if slow_refusals > 1:
                    stop.set()
                    raise EndpointNotStartedError("the endpoint did not start")
            if response.status_code in TRANSIENT_STATUSES:
                if attempt + 1 < RATE_LIMIT_RETRIES:
                    wait = parse_retry_after(
                        response.headers.get("Retry-After"), cap=RATE_LIMIT_SLEEP_MAX_SECONDS
                    )
                    backoff = min(
                        RATE_LIMIT_SLEEP_SECONDS * 2**attempt, RATE_LIMIT_SLEEP_MAX_SECONDS
                    )
                    # Interruptible: a refusal elsewhere ends the wait, and the loop top returns.
                    stop.wait(backoff if wait is None else wait)
                continue
            response.raise_for_status()
            content: Any = response.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            return None, 0.0
        elapsed_ms = (time.perf_counter() - started) * 1000
        return (content if isinstance(content, str) else None), elapsed_ms
    return None, 0.0


def latency_of(results: Sequence[Answer]) -> Latency:
    """Percentiles over the answered calls; every call, answered or not, counts toward ``calls``."""
    timings = [ms for content, ms in results if content is not None]
    return Latency(
        p50_ms=percentile(timings, 0.5),
        p95_ms=percentile(timings, 0.95),
        calls=len(results),
        errors=len(results) - len(timings),
    )


def replay_holdout(
    endpoint: Endpoint,
    rows: Sequence[Mapping[str, Any]],
    *,
    concurrency: int = 4,
    timeout: float = CHAT_TIMEOUT_SECONDS,
    on_result: Callable[[int, str | None, float], None] | None = None,
) -> tuple[list[str | None], Latency]:
    """Send each row's ``messages`` to the endpoint; ``None`` where the call failed.

    A 402 (the account is out of credits) stops the replay: no further call is
    sent, a call already in flight still lands, and once those have been
    reported :class:`InsufficientCreditsError` is raised. The refused row is
    never reported to ``on_result`` -- it is neither answered nor failed -- nor
    is a row that was never sent. An endpoint that does not start stops it the
    same way, with :class:`EndpointNotStartedError`.

    Results keep the rows' order. At most ``concurrency`` calls are in flight,
    so the replay never becomes a load test of a serverless replica.
    ``on_result(index, answer, ms)`` hears each row the moment it lands, so a
    caller can keep what an interrupted replay already paid for; an interrupt
    cancels the rows not yet sent, hears those already sent, and propagates. A second
    interrupt does not end that wait, as the pool still joins its workers; a third does,
    and loses the answers still on the way. Those that arrived are reported as the
    replay is left. A row whose report raised is reported once more, since an interrupt
    may have cut it short, so ``on_result`` must take the same row twice. Every call goes through one
    keep-alive pool of ``concurrency`` connections, so a call's time is
    the model's and the gateway's, not a fresh TCP and TLS handshake.
    """
    workers = max(1, concurrency)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(pool_connections=1, pool_maxsize=workers))
    session.mount("http://", HTTPAdapter(pool_connections=1, pool_maxsize=workers))

    stop = threading.Event()
    refusal: InsufficientCreditsError | EndpointNotStartedError | None = None

    # Written by the worker itself: an interrupt can leave a sent call without its future below.
    answers: dict[int, Answer] = {}
    reports: Counter[int] = Counter()  # attempts at a row's report; 2 is the last
    reported: set[int] = set()

    def call(index: int, row: Mapping[str, Any]) -> None:
        answer = _completion(session, endpoint, row["messages"], timeout, stop)
        if answer is not None:
            answers[index] = answer

    def report(index: int) -> None:
        if index not in answers or index in reported or reports[index] > 1:
            return
        reports[index] += 1
        if on_result is not None:
            on_result(index, *answers[index])
        reported.add(index)  # after: a report Ctrl+C cut short is made again

    try:
        with session, ThreadPoolExecutor(max_workers=workers) as pool:
            futures: dict[Future[None], int] = {}

            def hear(future: Future[None]) -> None:
                nonlocal refusal
                try:
                    future.result()
                except (InsufficientCreditsError, EndpointNotStartedError) as exc:
                    refusal = exc  # keep draining: the calls still in flight were paid for
                    return
                report(futures[future])

            try:
                for index, row in enumerate(rows):
                    futures[pool.submit(call, index, row)] = index
                for future in as_completed(futures):
                    hear(future)
            except BaseException as exc:
                stop.set()  # no call waiting out a refusal asks again
                if isinstance(exc, KeyboardInterrupt):
                    warnings.warn(
                        "Interrupted: waiting for the replay calls already sent, "
                        "which can take several minutes.",
                        stacklevel=2,
                    )
                pool.shutdown(wait=False, cancel_futures=True)
                # The calls already sent are paid for: hand each answer over as it lands.
                # Cancelled ones are left out, as ``as_completed`` would wait on them for ever.
                for future in as_completed(
                    [
                        sent
                        for sent, index in futures.items()
                        if index not in reported and not sent.cancelled()
                    ]
                ):
                    with contextlib.suppress(Exception):  # the interrupt is what propagates
                        hear(future)
                raise
    finally:
        # The pool has waited for its workers, unless a third Ctrl+C cut that short. This takes what
        # the loops above did not reach: a call interrupted before its future was kept, and the
        # answers that landed after a second Ctrl+C left the loop over them.
        for index in sorted(answers):
            with contextlib.suppress(Exception):
                report(index)
    if refusal is not None:
        raise refusal
    results = [answers.get(index, (None, 0.0)) for index in range(len(rows))]
    return [content for content, _ in results], latency_of(results)


__all__ = [
    "CHAT_TIMEOUT_SECONDS",
    "OUT_OF_CREDITS_STATUS",
    "RATE_LIMIT_RETRIES",
    "RATE_LIMIT_SLEEP_MAX_SECONDS",
    "RATE_LIMIT_SLEEP_SECONDS",
    "SLOW_REFUSAL_SECONDS",
    "TRANSIENT_STATUSES",
    "Answer",
    "CandidateResult",
    "Endpoint",
    "EndpointNotStartedError",
    "Latency",
    "Winner",
    "frontier",
    "latency_of",
    "percentile",
    "replay_holdout",
]
