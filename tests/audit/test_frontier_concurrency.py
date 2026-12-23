"""Replay in shards over real connections: the stop flag, keep-alive, timeouts and an interrupt."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
import json
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, ClassVar, override

import pytest
import requests
from tests.typing_helpers import PytestMonkeyPatch, RequestsMocker

from dagnam._core.exceptions import InsufficientCreditsError
from dagnam.audit.frontier import (
    CHAT_TIMEOUT_SECONDS,
    Endpoint,
    EndpointNotStartedError,
    replay_holdout,
)

ENDPOINT = Endpoint(base_url="https://x", model="dep-1", api_key="dk-secret")


def _rows(n: int) -> list[dict[str, Any]]:
    return [{"messages": [{"role": "user", "content": f"q{i}"}]} for i in range(n)]


CHAT_URL = "https://x/v1/chat/completions"


class _StopSeen(threading.Event):
    """The replay's stop flag, which also tells the test the moment it is raised."""

    raised = threading.Event()

    @override
    def set(self) -> None:
        super().set()
        type(self).raised.set()


@pytest.fixture
def stop_seen(monkeypatch: PytestMonkeyPatch) -> threading.Event:
    """Set once the replay under test has raised its stop flag (only ``frontier`` is patched)."""
    _StopSeen.raised = threading.Event()
    monkeypatch.setattr(
        sys.modules["dagnam.audit.frontier"], "threading", SimpleNamespace(Event=_StopSeen)
    )
    return _StopSeen.raised


@pytest.fixture
def serve_status() -> Iterator[Callable[[Callable[[str], int]], tuple[Endpoint, list[str]]]]:
    """A real HTTP chat endpoint on localhost whose status per call is ``respond(content)``.

    Real, because ``requests_mock`` holds a lock while its handler runs, so a
    call could never wait for another one there.
    """
    servers: list[ThreadingHTTPServer] = []

    def serve(respond: Callable[[str], int]) -> tuple[Endpoint, list[str]]:
        calls: list[str] = []

        class Route(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                content = json.loads(self.rfile.read(length))["messages"][-1]["content"]
                calls.append(content)
                status = respond(content)
                body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            @override
            def log_message(self, format: str, *args: Any) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Route)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return Endpoint(f"http://127.0.0.1:{server.server_address[1]}", "dep-1", "dk"), calls

    yield serve
    for server in servers:
        server.shutdown()
        server.server_close()


def test_a_402_in_one_shard_stops_the_others_and_keeps_what_they_answered(
    serve_status: Callable[[Callable[[str], int]], tuple[Endpoint, list[str]]],
    stop_seen: threading.Event,
) -> None:
    """No storm of calls against an empty account; a call already in flight still lands."""
    # No refusal until all three have sent: a shard not yet sent when stop goes up sends nothing.
    all_in_flight = threading.Barrier(3, timeout=30.0)

    def respond(content: str) -> int:
        all_in_flight.wait()
        if content == "q0":
            return 402
        assert stop_seen.wait(timeout=30.0)  # answered only after the refusal is recorded
        return 200

    endpoint, calls = serve_status(respond)
    landed: list[int] = []

    with pytest.raises(InsufficientCreditsError):
        replay_holdout(
            endpoint, _rows(60), concurrency=3, on_result=lambda i, _a, _ms: landed.append(i)
        )

    assert sorted(calls) == ["q0", "q1", "q2"]  # the three shards' first calls, nothing like 60
    assert sorted(landed) == [1, 2]  # the two in flight still land; the refused row does not


def test_a_shard_waiting_out_a_429_returns_at_once_on_a_402_and_asks_no_more(
    serve_status: Callable[[Callable[[str], int]], tuple[Endpoint, list[str]]],
    monkeypatch: PytestMonkeyPatch,
) -> None:
    asked = threading.Event()

    def respond(content: str) -> int:
        if content == "q0":
            assert asked.wait(timeout=30.0)  # refuse only once the other shard is backing off
            return 402
        asked.set()
        return 429

    # A backoff that, slept through, would outlast the test: it must be cut short.
    monkeypatch.setattr(sys.modules["dagnam.audit.frontier"], "RATE_LIMIT_SLEEP_SECONDS", 600.0)
    monkeypatch.setattr(sys.modules["dagnam.audit.frontier"], "RATE_LIMIT_SLEEP_MAX_SECONDS", 600.0)
    endpoint, calls = serve_status(respond)
    started = time.monotonic()

    with pytest.raises(InsufficientCreditsError):
        replay_holdout(endpoint, _rows(2), concurrency=2)

    assert time.monotonic() - started < 30.0
    assert sorted(calls) == ["q0", "q1"]  # q1's one 429 -- never asked again


class _ChatHandler(BaseHTTPRequestHandler):
    """A keep-alive OpenAI-compatible endpoint that records which connection each call used."""

    protocol_version = "HTTP/1.1"
    connections: ClassVar[set[tuple[str, int]]] = set()

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        content = json.loads(self.rfile.read(length))["messages"][-1]["content"]
        type(self).connections.add(self.client_address)
        body = json.dumps({"choices": [{"message": {"content": f"a:{content}"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        return  # the test output is not an access log


def test_the_replay_reuses_its_connections() -> None:
    # A new TCP+TLS connection per call; the latency the report put beside the
    # vendor's was mostly the handshake. One pool: at most `concurrency` connections.
    _ChatHandler.connections = set()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = Endpoint(f"http://127.0.0.1:{server.server_address[1]}", "dep-1", "dk")
        answers, latency = replay_holdout(endpoint, _rows(12), concurrency=2)
    finally:
        server.shutdown()
        server.server_close()

    assert answers == [f"a:q{i}" for i in range(12)]
    assert latency.errors == 0
    assert len(_ChatHandler.connections) <= 2


def test_an_endpoint_that_never_starts_ends_the_replay_after_two_long_holds(
    requests_mock: RequestsMocker, monkeypatch: PytestMonkeyPatch
) -> None:
    # ``dagnam.audit.frontier`` the attribute is the function the package exports.
    module = import_module("dagnam.audit.frontier")
    monkeypatch.setattr(module, "SLOW_REFUSAL_SECONDS", -1.0)  # every 503 is slow
    requests_mock.post(CHAT_URL, status_code=503, headers={"Retry-After": "0"})
    with pytest.raises(EndpointNotStartedError):
        replay_holdout(ENDPOINT, _rows(20), concurrency=2)
    assert requests_mock.call_count <= 4  # two calls in flight, two attempts each


def test_a_replay_call_gives_up_connecting_long_before_the_hold(
    requests_mock: RequestsMocker,
) -> None:
    requests_mock.post(CHAT_URL, **{"json": {"choices": [{"message": {"content": "a"}}]}})
    replay_holdout(ENDPOINT, _rows(1))
    assert requests_mock.request_history[-1].timeout == (30, CHAT_TIMEOUT_SECONDS)


def test_an_interrupt_still_hears_the_calls_already_sent(monkeypatch: PytestMonkeyPatch) -> None:
    """A call in flight at Ctrl+C is billed, so its answer must reach the caller."""
    second_sent = threading.Event()
    interrupted = threading.Event()

    def post(_session: requests.Session, _url: str, **kwargs: Any) -> Any:
        if kwargs["json"]["messages"][-1]["content"] == "q0":
            assert second_sent.wait(5)
        else:
            second_sent.set()
            assert interrupted.wait(5)
        body = {"choices": [{"message": {"content": "ok"}}]}
        return SimpleNamespace(status_code=200, json=lambda: body, raise_for_status=lambda: None)

    landed: list[int] = []

    def on_result(index: int, _answer: str | None, _ms: float) -> None:
        landed.append(index)
        if index == 0:
            interrupted.set()
            raise KeyboardInterrupt

    monkeypatch.setattr(requests.Session, "post", post)
    with pytest.raises(KeyboardInterrupt):
        replay_holdout(ENDPOINT, _rows(3), concurrency=2, on_result=on_result)
    assert landed[:2] == [0, 1]


def test_a_failing_result_callback_stops_the_replay_without_an_interrupt_notice(
    requests_mock: RequestsMocker, recwarn: pytest.WarningsRecorder
) -> None:
    requests_mock.post(CHAT_URL, json={"choices": [{"message": {"content": "a"}}]})

    def broken(_index: int, _answer: str | None, _seconds: float) -> None:
        raise ValueError("disk full")

    with pytest.raises(ValueError, match="disk full"):
        replay_holdout(ENDPOINT, _rows(1), on_result=broken)
    assert not recwarn.list
