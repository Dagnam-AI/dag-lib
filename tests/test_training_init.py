"""training.init gates uploads and stamps reporter events."""

from __future__ import annotations

import importlib
import json
import threading
from types import SimpleNamespace

import pytest
import requests_mock


@pytest.fixture
def training_mod(tmp_path, monkeypatch):
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(tmp_path / "metrics.jsonl"))
    import dagnam.training as training

    importlib.reload(training)
    training._reset()
    yield training
    training._reset()


def test_internal_mode_never_uploads(training_mod, monkeypatch):
    started = {"count": 0}
    monkeypatch.setattr(
        training_mod,
        "_start_uploader",
        lambda *args, **kwargs: started.__setitem__("count", started["count"] + 1),
    )
    monkeypatch.setenv("DAGNAM_INTERNAL", "1")

    training_mod.init(project_id="proj_1")

    assert started["count"] == 0


def test_offline_falls_back_to_file_only(training_mod, monkeypatch):
    from dagnam._core import auth
    from dagnam._core.exceptions import AuthError

    started = {"count": 0}
    monkeypatch.setattr(
        training_mod,
        "_start_uploader",
        lambda *args, **kwargs: started.__setitem__("count", started["count"] + 1),
    )
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)

    def no_key():
        raise AuthError("no key")

    monkeypatch.setattr(auth, "get_api_key", no_key)
    training_mod.init(project_id="proj_1")

    assert started["count"] == 0


def test_online_starts_uploader_and_stamps_schema(training_mod, monkeypatch):
    from dagnam._core import auth

    started = {"count": 0}
    monkeypatch.setattr(
        training_mod,
        "_start_uploader",
        lambda *args, **kwargs: started.__setitem__("count", started["count"] + 1),
    )
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.setattr(auth, "get_api_key", lambda: "sk_test")

    training_mod.init(project_id="proj_1", name="run-fixed")
    training_mod.report_metric(epoch=0, step=1, metrics={"loss": 1.0})

    assert started["count"] == 1
    with open(training_mod._metrics_path, encoding="utf-8") as metrics_file:
        last = [json.loads(line) for line in metrics_file if line.strip()][-1]
    assert last["schema_version"] == "1"


def test_invalid_mode_raises(training_mod):
    with pytest.raises(ValueError, match="mode must be"):
        training_mod.init(project_id="p1", mode="bogus")


def test_mode_off_never_uploads(training_mod, monkeypatch):
    started = {"count": 0}
    monkeypatch.setattr(
        training_mod,
        "_start_uploader",
        lambda *_a, **_kw: started.__setitem__("count", started["count"] + 1),
    )
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    training_mod.init(project_id="p1", mode="off")
    assert started["count"] == 0


def test_project_id_env_overrides_arg(training_mod, monkeypatch):
    monkeypatch.setenv("DAGNAM_PROJECT_ID", "env-proj")
    monkeypatch.setattr(training_mod, "_start_uploader", lambda *_a, **_kw: None)
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    training_mod.init(project_id="arg-proj", mode="off")
    assert training_mod._project_id == "env-proj"


# ---------------------------------------------------------------- reporter branches


def test_report_system_includes_all_fields(training_mod):
    training_mod.report_system(
        gpu_utilization=0.5, gpu_memory_used=10, gpu_memory_total=20, cpu_percent=0.3
    )
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert event["type"] == "system"
    assert event["gpu_utilization"] == 0.5
    assert event["gpu_memory_used"] == 10
    assert event["gpu_memory_total"] == 20
    assert event["cpu_percent"] == 0.3


def test_report_system_omits_none_fields(training_mod):
    training_mod.report_system()
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert event == {"type": "system", "timestamp": event["timestamp"]}


def test_report_log_writes_level_and_message(training_mod):
    training_mod.report_log(level="warning", message="heads up")
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert event == {
        "type": "log",
        "timestamp": event["timestamp"],
        "level": "warning",
        "message": "heads up",
    }


def test_report_error_includes_epoch_and_step(training_mod):
    training_mod.report_error(category="user_code", technical_summary="boom", epoch=3, step=7)
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert event["epoch"] == 3
    assert event["step"] == 7
    assert "traceback" not in event
    assert training_mod._run_failed is True


def test_report_error_omits_epoch_step_and_includes_traceback(training_mod):
    # No epoch/step (191->193, 193->195 false legs) but a traceback (196).
    training_mod.report_error(
        category="user_code", technical_summary="boom", traceback="Traceback ..."
    )
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert "epoch" not in event
    assert "step" not in event
    assert event["traceback"] == "Traceback ..."


def test_report_progress_writes_counters(training_mod):
    training_mod.report_progress(epoch=1, total_epochs=4, step=2, total_steps=8)
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert event["type"] == "progress"
    assert event["epoch"] == 1
    assert event["total_epochs"] == 4
    assert event["step"] == 2
    assert event["total_steps"] == 8


def test_report_metric_writes_metrics(training_mod):
    training_mod.report_metric(epoch=0, step=1, metrics={"loss": 0.25})
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        event = [json.loads(line) for line in fh if line.strip()][-1]
    assert event["type"] == "metric"
    assert event["metrics"] == {"loss": 0.25}


# ---------------------------------------------------------------- helper internals


def test_configured_metrics_path_swallows_errors(training_mod, monkeypatch):
    import dagnam._core.config as config_mod

    def _boom(_key):
        raise RuntimeError("config unavailable")

    monkeypatch.setattr(config_mod, "get_config_value", _boom)
    assert training_mod._configured_metrics_path() is None


def test_configured_metrics_path_returns_configured_string(training_mod, monkeypatch):
    # Non-empty string -> returned verbatim (line 48 true leg).
    import dagnam._core.config as config_mod

    monkeypatch.setattr(config_mod, "get_config_value", lambda _key: "/tmp/configured.jsonl")
    assert training_mod._configured_metrics_path() == "/tmp/configured.jsonl"


def test_configured_metrics_path_none_for_non_string(training_mod, monkeypatch):
    # Falsy/non-string value -> None (line 48 false leg).
    import dagnam._core.config as config_mod

    monkeypatch.setattr(config_mod, "get_config_value", lambda _key: 123)
    assert training_mod._configured_metrics_path() is None


def test_resolve_metrics_path_uses_configured_when_no_env(training_mod, monkeypatch):
    # No DAGNAM_METRICS_PATH -> config path wins, not a fallback (lines 56-58).
    monkeypatch.delenv("DAGNAM_METRICS_PATH", raising=False)
    monkeypatch.setattr(training_mod, "_configured_metrics_path", lambda: "/tmp/cfg.jsonl")
    assert training_mod._resolve_metrics_path() == ("/tmp/cfg.jsonl", False)


def test_resolve_metrics_path_falls_back_to_default(training_mod, monkeypatch):
    # No env, no config -> default path flagged as fallback (lines 56, 60).
    monkeypatch.delenv("DAGNAM_METRICS_PATH", raising=False)
    monkeypatch.setattr(training_mod, "_configured_metrics_path", lambda: None)
    path, is_fallback = training_mod._resolve_metrics_path()
    assert path == training_mod._DEFAULT_METRICS_PATH
    assert is_fallback is True


def test_get_file_warns_on_fallback_path(training_mod, monkeypatch, tmp_path, capsys):
    # Exercise the `if _using_fallback_path: _warn_fallback_once()` arm (line 86).
    training_mod._close_file()
    target = tmp_path / "fallback.jsonl"
    training_mod._metrics_path = str(target)
    training_mod._using_fallback_path = True
    training_mod._fallback_warning_emitted = False
    training_mod._file = None
    training_mod._get_file()
    training_mod._close_file()
    assert "training_metrics_path" in capsys.readouterr().err


def test_warn_fallback_once_is_idempotent(training_mod, capsys):
    training_mod._fallback_warning_emitted = False
    training_mod._warn_fallback_once()
    training_mod._warn_fallback_once()
    assert capsys.readouterr().err.count("training_metrics_path") == 1


def test_warn_fallback_swallows_stderr_failure(training_mod, monkeypatch):
    training_mod._fallback_warning_emitted = False

    class _BadStderr:
        def write(self, _msg):
            raise OSError("closed stream")

    monkeypatch.setattr(training_mod.sys, "stderr", _BadStderr())
    training_mod._warn_fallback_once()  # must not raise


def test_close_file_swallows_close_error(training_mod, monkeypatch):
    class _BadFile:
        closed = False

        def close(self):
            raise OSError("cannot close")

    training_mod._file = _BadFile()
    training_mod._close_file()  # must not raise
    assert training_mod._file is None


def test_write_event_swallows_serialization_failure(training_mod, monkeypatch):
    def _boom(*_a, **_kw):
        raise RuntimeError("no file")

    monkeypatch.setattr(training_mod, "_get_file", _boom)
    training_mod._write_event({"type": "metric"})  # must not raise


def test_get_file_resolves_path_when_unset(training_mod, tmp_path, monkeypatch):
    # Force the lazy `if _metrics_path is None` resolution leg (line 83).
    target = tmp_path / "lazy.jsonl"
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(target))
    training_mod._close_file()
    training_mod._metrics_path = None
    training_mod._get_file()
    training_mod._close_file()
    assert training_mod._metrics_path == str(target)


def test_get_file_skips_makedirs_for_empty_parent(training_mod, tmp_path, monkeypatch):
    # Defensive false leg of `if parent:` (branch 88->90): os.path.dirname can
    # only be "" if abspath yields no directory, which never happens normally,
    # so stub dirname to "" to pin the guard.
    target = tmp_path / "noparent.jsonl"
    monkeypatch.setenv("DAGNAM_METRICS_PATH", str(target))
    training_mod._close_file()
    training_mod._metrics_path = str(target)
    training_mod._file = None
    real_dirname = training_mod.os.path.dirname
    monkeypatch.setattr(
        training_mod.os.path,
        "dirname",
        lambda p: "" if str(p).endswith("noparent.jsonl") else real_dirname(p),
    )
    training_mod._get_file()
    training_mod._close_file()
    assert target.is_file()


def test_write_training_state_returns_without_dir(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_TRAINING_DIR", raising=False)
    training_mod.write_training_state(epoch=1, step=1, latest_checkpoint_path=None)  # no-op


def test_write_training_state_swallows_errors(training_mod, monkeypatch, tmp_path):
    monkeypatch.setenv("DAGNAM_TRAINING_DIR", str(tmp_path))

    def _boom(*_a, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(training_mod.os, "replace", _boom)
    training_mod.write_training_state(
        epoch=1, step=1, latest_checkpoint_path=None
    )  # must not raise


def test_sdk_version_returns_string(training_mod):
    assert isinstance(training_mod._sdk_version(), str)


def test_sdk_version_unknown_when_package_missing(training_mod, monkeypatch):
    from importlib import metadata

    def _missing(_name):
        raise metadata.PackageNotFoundError("dagnam")

    monkeypatch.setattr(metadata, "version", _missing)
    assert training_mod._sdk_version() == "0+unknown"


def test_sdk_version_unknown_on_unexpected_error(training_mod, monkeypatch):
    import importlib

    real_import = importlib.import_module

    def _boom(name, *args, **kwargs):
        if name == "importlib.metadata":
            raise RuntimeError("broken")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _boom)
    # _sdk_version imports importlib.metadata via a from-import; force failure by
    # poisoning the cached module so the import inside the function raises.
    monkeypatch.setitem(__import__("sys").modules, "importlib.metadata", None)
    assert training_mod._sdk_version() == "0+unknown"


def test_generated_name_delegates_to_naming(training_mod, monkeypatch):
    import dagnam._core.naming as naming_mod

    monkeypatch.setattr(naming_mod, "generate_run_name", lambda: "happy-otter")
    assert training_mod._generated_name() == "happy-otter"


# ---------------------------------------------------------------- uploader lifecycle


class _FakeRun(dict):
    pass


def _wire_uploader_deps(training_mod, monkeypatch, *, run_loop=None):
    """Stub the lazily-imported _core modules used by _start_uploader."""
    import dagnam._core.auth as auth_mod

    monkeypatch.setattr(auth_mod, "get_api_url", lambda: "https://api.test")
    monkeypatch.setattr(auth_mod, "get_api_key", lambda: "sk_test")

    class _FakeClient:
        def bind_run_token(self, _run_id, _token, *, platform=False):
            pass

        def __init__(self, _url, _key):
            pass

        def register_local_run(self, *, project_id, framework, config):
            assert project_id
            assert framework
            assert config is not None
            return _FakeRun(id="run-1")

        def mint_run_token(self, _run_id):
            return {"token": "tok"}

    import dagnam._core.client as client_mod

    monkeypatch.setattr(client_mod, "DagnamClient", _FakeClient)

    import dagnam._core.metrics_uploader as up_mod

    def _default_loop(**_kw):
        return 0

    monkeypatch.setattr(up_mod, "run_upload_loop", run_loop or _default_loop)
    monkeypatch.setattr(up_mod, "is_terminal_upload_error", lambda _exc: True)

    class _FakeSink:
        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(up_mod, "HTTPSink", _FakeSink)


def test_start_uploader_runs_loop_and_finalizes(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    loop_done = threading.Event()

    def _loop(**_kw):
        loop_done.set()
        return 0

    _wire_uploader_deps(training_mod, monkeypatch, run_loop=_loop)

    training_mod._start_uploader("p1", "pytorch", "run-x")
    assert training_mod._uploader_thread is not None
    training_mod._uploader_thread.join(timeout=5.0)
    assert loop_done.is_set()
    assert training_mod._finalize_registered is True

    # _finalize_stream emits one terminal event and joins the thread.
    training_mod._finalize_stream()
    assert training_mod._stream_finalized is True
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    assert events[-1]["type"] == "complete"


def test_start_uploader_only_registers_atexit_once(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    registered = {"count": 0}
    monkeypatch.setattr(
        training_mod.atexit,
        "register",
        lambda *_a, **_kw: registered.__setitem__("count", registered["count"] + 1),
    )
    _wire_uploader_deps(training_mod, monkeypatch)

    training_mod._start_uploader("p1", "pytorch", "run-a")
    training_mod._uploader_thread.join(timeout=5.0)
    first = registered["count"]
    # Second call: thread finished -> not alive -> starts a new one, but the
    # finalize atexit is already registered so it must NOT register again.
    training_mod._start_uploader("p1", "pytorch", "run-b")
    training_mod._uploader_thread.join(timeout=5.0)
    assert registered["count"] == first  # no additional _finalize_stream registration


def test_start_uploader_skips_when_thread_alive(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)

    class _AliveThread:
        def is_alive(self):
            return True

    training_mod._uploader_thread = _AliveThread()  # type: ignore[assignment]
    _wire_uploader_deps(training_mod, monkeypatch)
    training_mod._start_uploader("p1", "pytorch", "run-x")
    # Still the same fake alive thread; _start_uploader returned early.
    assert isinstance(training_mod._uploader_thread, _AliveThread)


def test_start_uploader_register_failure_disables_streaming(training_mod, monkeypatch, capsys):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    import dagnam._core.auth as auth_mod

    monkeypatch.setattr(auth_mod, "get_api_url", lambda: "https://api.test")
    monkeypatch.setattr(auth_mod, "get_api_key", lambda: "sk_test")

    class _FailClient:
        def bind_run_token(self, _run_id, _token, *, platform=False):
            pass

        def __init__(self, _url, _key):
            pass

        def register_local_run(self, **_kw):
            raise RuntimeError("tier limit")

    import dagnam._core.client as client_mod

    monkeypatch.setattr(client_mod, "DagnamClient", _FailClient)
    import dagnam._core.metrics_uploader as up_mod

    monkeypatch.setattr(up_mod, "HTTPSink", object)
    monkeypatch.setattr(up_mod, "run_upload_loop", lambda **_kw: 0)
    monkeypatch.setattr(up_mod, "is_terminal_upload_error", lambda _e: True)

    training_mod._start_uploader("p1", "pytorch", "run-x")
    assert training_mod._uploader_thread is None
    assert "could not register local run" in capsys.readouterr().err


def test_loop_surfaces_unexpected_error(training_mod, monkeypatch, capsys):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)

    def _loop(**_kw):
        raise RuntimeError("network blip")

    _wire_uploader_deps(training_mod, monkeypatch, run_loop=_loop)
    # Non-terminal error must be surfaced on stderr.
    monkeypatch.setattr(
        __import__("dagnam._core.metrics_uploader", fromlist=["is_terminal_upload_error"]),
        "is_terminal_upload_error",
        lambda _exc: False,
    )
    training_mod._start_uploader("p1", "pytorch", "run-x")
    training_mod._uploader_thread.join(timeout=5.0)
    assert "streaming stopped unexpectedly" in capsys.readouterr().err


def test_loop_terminal_error_is_quiet(training_mod, monkeypatch, capsys):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)

    def _loop(**_kw):
        raise RuntimeError("409 conflict")

    _wire_uploader_deps(training_mod, monkeypatch, run_loop=_loop)
    training_mod._start_uploader("p1", "pytorch", "run-x")
    training_mod._uploader_thread.join(timeout=5.0)
    assert "streaming stopped unexpectedly" not in capsys.readouterr().err


def test_loop_refresh_client_mints_token(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    captured: dict[str, object] = {}

    def _loop(**kw):
        # Exercise the refresh_client closure passed into HTTPSink.
        captured["refresh"] = kw
        return 0

    import dagnam._core.auth as auth_mod

    monkeypatch.setattr(auth_mod, "get_api_url", lambda: "https://api.test")
    monkeypatch.setattr(auth_mod, "get_api_key", lambda: "sk_test")

    class _FakeClient:
        def bind_run_token(self, _run_id, _token, *, platform=False):
            pass

        def __init__(self, _url, _key):
            pass

        def register_local_run(self, **_kw):
            return _FakeRun(id="run-1")

        def mint_run_token(self, _run_id):
            return {"token": "tok"}

    import dagnam._core.client as client_mod

    monkeypatch.setattr(client_mod, "DagnamClient", _FakeClient)
    import dagnam._core.metrics_uploader as up_mod

    refresh_holder: dict[str, object] = {}

    class _CapturingSink:
        def __init__(self, _client, _run_id, *, source=None, refresh_client=None):
            refresh_holder["refresh_client"] = refresh_client

    monkeypatch.setattr(up_mod, "HTTPSink", _CapturingSink)
    monkeypatch.setattr(up_mod, "run_upload_loop", _loop)
    monkeypatch.setattr(up_mod, "is_terminal_upload_error", lambda _e: True)

    training_mod._start_uploader("p1", "pytorch", "run-x")
    training_mod._uploader_thread.join(timeout=5.0)
    refresh = refresh_holder["refresh_client"]
    assert callable(refresh)
    refreshed = refresh()  # type: ignore[operator]
    assert isinstance(refreshed, _FakeClient)


# ---------------------------------------------------------------- attach mode (platform worker)


def test_online_context_attached_needs_no_project_id(training_mod, monkeypatch):
    from dagnam._core import auth

    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")
    monkeypatch.setattr(auth, "get_api_key", lambda: "run_token")
    training_mod._project_id = None
    assert training_mod._online_context() is True


def test_online_context_attached_still_requires_key(training_mod, monkeypatch):
    from dagnam._core import auth
    from dagnam._core.exceptions import AuthError

    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")

    def no_key():
        raise AuthError("no key")

    monkeypatch.setattr(auth, "get_api_key", no_key)
    training_mod._project_id = None
    assert training_mod._online_context() is False


def test_online_context_offline_without_project_or_job_id(training_mod, monkeypatch):
    from dagnam._core import auth

    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    monkeypatch.setattr(auth, "get_api_key", lambda: "sk_test")
    training_mod._project_id = ""
    assert training_mod._online_context() is False


def test_online_context_internal_wins_over_job_id(training_mod, monkeypatch):
    monkeypatch.setenv("DAGNAM_INTERNAL", "1")
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")
    training_mod._project_id = "p1"
    assert training_mod._online_context() is False


def test_init_attached_starts_uploader_without_project_id(training_mod, monkeypatch):
    from dagnam._core import auth

    started: list[tuple[object, ...]] = []
    monkeypatch.setattr(training_mod, "_start_uploader", lambda *args: started.append(args))
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.delenv("DAGNAM_PROJECT_ID", raising=False)
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")
    monkeypatch.setattr(auth, "get_api_key", lambda: "run_token")

    training_mod.init(project_id="", name="run-fixed")

    assert started == [("", "pytorch", "run-fixed")]


def test_start_uploader_attaches_to_platform_job(training_mod, monkeypatch, capsys):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")
    import dagnam._core.auth as auth_mod

    monkeypatch.setattr(auth_mod, "get_api_url", lambda: "https://api.test")
    monkeypatch.setattr(auth_mod, "get_api_key", lambda: "run_token")

    constructed: list[tuple[str, str]] = []

    class _RunTokenClient:
        def bind_run_token(self, _run_id, _token, *, platform=False):
            pass

        def __init__(self, url, key):
            constructed.append((url, key))

        def register_local_run(self, **_kw):
            raise AssertionError("attach mode must never register a run")

        def mint_run_token(self, _run_id):
            raise AssertionError("attach mode must never mint a token")

    import dagnam._core.client as client_mod

    monkeypatch.setattr(client_mod, "DagnamClient", _RunTokenClient)
    import dagnam._core.metrics_uploader as up_mod

    sink_args: dict[str, object] = {}

    class _CapturingSink:
        def __init__(self, client, run_id, *, source=None, refresh_client=None):
            sink_args.update(
                client=client, run_id=run_id, source=source, refresh_client=refresh_client
            )

    loop_args: dict[str, object] = {}

    def _loop(**kw):
        loop_args.update(kw)
        return 0

    monkeypatch.setattr(up_mod, "HTTPSink", _CapturingSink)
    monkeypatch.setattr(up_mod, "run_upload_loop", _loop)
    monkeypatch.setattr(up_mod, "is_terminal_upload_error", lambda _e: True)

    training_mod._start_uploader("", "pytorch", "run-x")
    training_mod._uploader_thread.join(timeout=5.0)

    assert constructed == [("https://api.test", "run_token")]
    assert isinstance(sink_args["client"], _RunTokenClient)
    assert sink_args["run_id"] == "job-9"
    assert sink_args["refresh_client"] is None
    source = sink_args["source"]
    assert isinstance(source, dict)
    assert source["kind"] == "local_attach"
    assert loop_args["job_id"] == "job-9"
    assert isinstance(loop_args["sink"], _CapturingSink)
    out = capsys.readouterr().out
    assert "attached to platform job 'job-9'" in out
    assert "streaming local run" not in out
    assert training_mod._finalize_registered is True


def test_start_uploader_local_mode_unaffected_by_missing_job_id(training_mod, monkeypatch, capsys):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    _wire_uploader_deps(training_mod, monkeypatch)
    training_mod._start_uploader("p1", "pytorch", "run-x")
    training_mod._uploader_thread.join(timeout=5.0)
    assert "streaming local run 'run-x'" in capsys.readouterr().out


# ---------------------------------------------------------------- which log lines a run uploads


def _capture_uploads(monkeypatch) -> list[tuple[str, str]]:
    """Run the real uploader against a client that records (run id, message or type)."""
    import dagnam._core.auth as auth_mod
    import dagnam._core.client as client_mod

    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    monkeypatch.delenv("DAGNAM_JOB_ID", raising=False)
    monkeypatch.setattr(auth_mod, "get_api_url", lambda: "https://api.test")
    monkeypatch.setattr(auth_mod, "get_api_key", lambda: "sk_test")
    uploads: list[tuple[str, str]] = []
    runs = iter(["run-1", "run-2"])

    class _RecordingClient:
        def bind_run_token(self, _run_id, _token, *, platform=False):
            pass

        def __init__(self, _url, _key):
            pass

        def register_local_run(self, **_kw):
            return {"id": next(runs)}

        def mint_run_token(self, _run_id):
            return {"token": "tok"}

        def upload_training_events(self, job_id, events, **_kw):
            uploads.extend((job_id, e.get("message", e["type"])) for e in events)

    monkeypatch.setattr(client_mod, "DagnamClient", _RecordingClient)
    return uploads


def _leave_previous_log(training_mod) -> None:
    with open(training_mod._metrics_path, "w", encoding="utf-8") as fh:
        fh.write('{"type": "log", "message": "previous"}\n{"type": "complete"}\n')


def test_new_local_run_does_not_resend_the_previous_log(training_mod, monkeypatch):
    # A second script run from the same folder appends to the same file. Re-sending
    # the old lines would hand the new run the old `complete` and close it.
    uploads = _capture_uploads(monkeypatch)
    _leave_previous_log(training_mod)

    training_mod.report_log("info", "before init")
    training_mod._close_file()  # reopening must not move where this run begins
    training_mod.init(project_id="p1")
    training_mod.report_log("info", "after init")
    training_mod._finalize_stream()

    assert uploads == [("run-1", "before init"), ("run-1", "after init"), ("run-1", "complete")]


def test_second_run_in_one_process_starts_after_the_first(training_mod, monkeypatch):
    uploads = _capture_uploads(monkeypatch)
    training_mod.init(project_id="p1")
    training_mod.report_log("info", "first")
    training_mod._finalize_stream()

    training_mod.init(project_id="p1")
    training_mod.report_log("info", "second")
    training_mod._finalize_stream()

    assert [message for run, message in uploads if run == "run-2"] == ["second", "complete"]


def _attached_run(training_mod, monkeypatch, job_id: str, message: str) -> None:
    """One platform process: attach, log a line, exit, and forget all module state."""
    monkeypatch.setenv("DAGNAM_JOB_ID", job_id)
    training_mod.init(project_id="")
    training_mod.report_log("info", message)
    training_mod._finalize_stream()
    training_mod._reset()


def test_a_new_uploader_does_not_need_an_open_log_to_skip_the_earlier_run(
    training_mod, monkeypatch
):
    uploads = _capture_uploads(monkeypatch)
    training_mod.init(project_id="p1")
    training_mod.report_log("info", "first")
    training_mod._finalize_stream()
    training_mod._close_file()

    training_mod._start_uploader("p1", "pytorch", "run-b")
    training_mod._finalize_stream()

    assert [message for run, message in uploads if run == "run-2"] == ["complete"]


def test_attached_job_replays_its_own_lines_after_a_restart(training_mod, monkeypatch):
    # DAGNAM_JOB_ID names the same job across restarts; event ids are file offsets,
    # so the platform drops what it already has and keeps what never arrived.
    uploads = _capture_uploads(monkeypatch)
    _attached_run(training_mod, monkeypatch, "job-9", "first attempt")
    uploads.clear()

    _attached_run(training_mod, monkeypatch, "job-9", "second attempt")

    assert [message for _, message in uploads] == [
        "first attempt",
        "complete",
        "second attempt",
        "complete",
    ]


def test_a_restarted_job_sends_nothing_a_local_run_wrote_in_between(training_mod, monkeypatch):
    # The local run's `complete` would close the job.
    uploads = _capture_uploads(monkeypatch)
    _attached_run(training_mod, monkeypatch, "job-9", "first attempt")
    monkeypatch.delenv("DAGNAM_JOB_ID")
    training_mod.init(project_id="p1")
    training_mod.report_log("info", "local run")
    training_mod._finalize_stream()
    training_mod._reset()
    uploads.clear()

    _attached_run(training_mod, monkeypatch, "job-9", "second attempt")

    assert uploads == [("job-9", "second attempt"), ("job-9", "complete")]


def test_another_job_does_not_send_a_leftover_log(training_mod, monkeypatch):
    uploads = _capture_uploads(monkeypatch)
    _leave_previous_log(training_mod)  # written by who knows which run
    _attached_run(training_mod, monkeypatch, "job-a", "from a")
    _attached_run(training_mod, monkeypatch, "job-b", "from b")

    assert uploads == [
        ("job-a", "from a"),
        ("job-a", "complete"),
        ("job-b", "from b"),
        ("job-b", "complete"),
    ]


# ---------------------------------------------------------------- _finalize_stream guards


def test_finalize_stream_noop_when_internal(training_mod, monkeypatch):
    monkeypatch.setenv("DAGNAM_INTERNAL", "1")
    training_mod._uploader_thread = object()  # type: ignore[assignment]
    training_mod._stream_finalized = False
    training_mod._finalize_stream()
    assert training_mod._stream_finalized is False  # early return


def test_finalize_stream_noop_without_thread(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    training_mod._uploader_thread = None
    training_mod._finalize_stream()  # early return, no error


def test_finalize_stream_noop_when_already_finalized(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    training_mod._uploader_thread = object()  # type: ignore[assignment]
    training_mod._stream_finalized = True
    training_mod._finalize_stream()  # early return


def test_finalize_stream_writes_failed_when_run_failed(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)

    class _DoneThread:
        def join(self, timeout=None):
            return None

    training_mod._uploader_thread = _DoneThread()  # type: ignore[assignment]
    training_mod._uploader_stop = None
    training_mod._stream_finalized = False
    training_mod._run_failed = True
    training_mod._finalize_stream()
    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        events = [json.loads(line) for line in fh if line.strip()]
    assert events[-1]["type"] == "failed"


def test_finalize_stream_sets_stop_event(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    stop = threading.Event()

    class _DoneThread:
        def join(self, timeout=None):
            return None

    training_mod._uploader_thread = _DoneThread()  # type: ignore[assignment]
    training_mod._uploader_stop = stop
    training_mod._stream_finalized = False
    training_mod._run_failed = False
    training_mod._finalize_stream()
    assert stop.is_set()


def test_server_mode_makes_no_request_and_reads_the_same_sidecars(training_mod, monkeypatch):
    monkeypatch.setenv("DAGNAM_INTERNAL", "1")
    monkeypatch.setenv("DAGNAM_JOB_ID", "job-9")
    monkeypatch.setenv("DAGNAM_API_KEY", "run-token")
    with requests_mock.Mocker() as mock:
        training_mod.init(project_id="p1")
        training_mod.report_metric(epoch=0, step=1, metrics={"loss": 1.0})
        training_mod._finalize_stream()
        assert mock.call_count == 0
    assert training_mod._uploader_thread is None


def test_the_failed_event_carries_the_reported_reason(training_mod, monkeypatch):
    monkeypatch.delenv("DAGNAM_INTERNAL", raising=False)
    training_mod._uploader_thread = SimpleNamespace(join=lambda **_kwargs: None)

    training_mod.report_error(category="user_code", technical_summary="boom")
    training_mod._finalize_stream()

    with open(training_mod._metrics_path, encoding="utf-8") as fh:
        last = [json.loads(line) for line in fh if line.strip()][-1]
    assert (last["type"], last["technical_summary"]) == ("failed", "boom")
