"""Versioned loopback diagnostics. Request threads never call the GUI."""

from __future__ import annotations

from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from signal_diagnostics import STALL_SECONDS, age_seconds, pipeline_issues


VERSION = 1
POLL_MS = 1000
STALE_AFTER_SECONDS = 4.0
EVENT_LIMIT = 100
HISTORY_LIMIT = 1000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class _Handler(BaseHTTPRequestHandler):
    def setup(self) -> None:
        self.request.settimeout(2.0)
        super().setup()

    def log_message(self, *args) -> None:
        pass

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        if status == 405:
            self.send_header("Allow", "GET")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self) -> None:
        diagnostics = self.server.diagnostics
        # Accept only the literal loopback address advertised by this process.
        if (self.headers.get_all("Host") != [diagnostics.authority]
                or "Origin" in self.headers
                or self.headers.get("Sec-Fetch-Site") == "cross-site"):
            self._json(403, {"error": {"code": "local_client_required"}})
        elif self.path == "/v1/status":
            self._json(200, diagnostics.status())
        elif self.path == "/v1/events":
            self._json(200, diagnostics.events())
        elif self.path == "/v1/history":
            status, payload = diagnostics.history()
            self._json(status, payload)
        else:
            self._json(404, {"error": {"code": "unknown_endpoint"}})

    def _method_not_allowed(self) -> None:
        self._json(405, {"error": {"code": "read_only"}})

    do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = _method_not_allowed


class AiDiagnostics:
    def __init__(self, directory: Path) -> None:
        self._lock = threading.Lock()
        self._events = deque(maxlen=EVENT_LIMIT)
        self._event_id = 0
        self._snapshot_id = 0
        self._snapshot_time = None
        self._captured_utc = None
        self._snapshot = None
        self._capture_error = None
        self._closed = False
        self._started_at = time.monotonic()
        self._pipeline_sources = {}
        self._pipeline = []
        self._pipeline_at = None
        self._pipeline_issues = set()
        self._pending_history = deque(maxlen=HISTORY_LIMIT)
        self._history_dropped = 0
        self._history_error = None
        self._monitor_stop = threading.Event()
        self._session = {"schema_version": VERSION, "pid": os.getpid(), "session_id": uuid.uuid4().hex}
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.diagnostics = self
        self.authority = f"127.0.0.1:{self._server.server_port}"
        self.status_url = f"http://{self.authority}/v1/status"
        self.events_url = f"http://{self.authority}/v1/events"
        self.history_url = f"http://{self.authority}/v1/history"
        self.history_path = directory / "ai_diagnostics_history.sqlite3"
        self.locator = directory / f"ai_diagnostics_{self._session['pid']}_{self._session['session_id']}.json"
        pending = self.locator.with_suffix(".tmp")
        self.discovery_error = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with pending.open("x", encoding="utf-8") as handle:
                json.dump({**self._session, "status_url": self.status_url, "events_url": self.events_url,
                           "history_url": self.history_url}, handle)
            pending.rename(self.locator)
        except OSError as exc:
            self.discovery_error = str(exc)
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.1,),
                                        name="ai-diagnostics", daemon=True)
        self._thread.start()
        self._monitor_thread = threading.Thread(target=self._monitor, name="ai-diagnostics-monitor", daemon=True)
        self._monitor_thread.start()

    def publish(self, snapshot: dict) -> None:
        # Detach from live objects and reject invalid JSON before it reaches readers.
        snapshot = json.loads(json.dumps(snapshot, allow_nan=False))
        with self._lock:
            self._snapshot = snapshot
            self._snapshot_id += 1
            self._snapshot_time = time.monotonic()
            self._captured_utc = _utc_now()
            self._capture_error = None

    def capture_failed(self, exc: Exception) -> None:
        message = f"{type(exc).__name__}: {exc}"[:512]
        with self._lock:
            previous = self._capture_error
            self._capture_error = message
        if previous != message:
            self.record("app", "snapshot_error", message)

    def record(self, component: str, code: str, message: str, *, slot: int | None = None,
               evidence: dict | None = None) -> None:
        with self._lock:
            self._event_id += 1
            event = {"id": self._event_id, "utc": _utc_now(), "component": component,
                     "code": code, "message": message[:512]}
            if slot is not None:
                event["slot"] = slot
            if evidence is not None:
                event["evidence"] = evidence
            self._events.append(event)
            if len(self._pending_history) == HISTORY_LIMIT:
                self._history_dropped += 1
            self._pending_history.append(event)

    def set_pipeline_sources(self, channels: dict) -> None:
        # Providers must read worker counters only; they may not call Tk.
        with self._lock:
            self._pipeline_sources = dict(channels)

    def _monitor(self) -> None:
        while not self._monitor_stop.is_set():
            self._sample_pipeline()
            self._flush_history()
            self._monitor_stop.wait(POLL_MS / 1000)
        self._flush_history()

    def _sample_pipeline(self) -> None:
        now = time.monotonic()
        with self._lock:
            sources = self._pipeline_sources
            snapshot_at = self._snapshot_time
            capture_error = self._capture_error
        channels = []
        issues = {}
        for slot, source in sorted(sources.items()):
            try:
                channel = source(now)
                channel["issues"] = pipeline_issues(channel)
                channels.append(channel)
                for code in channel["issues"]:
                    issues[(slot, code)] = channel
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"[:512]
                channels.append({"slot": slot, "error": message})
                issues[(slot, "pipeline_sample_error")] = {"error": message}
        ui_age = age_seconds(now, snapshot_at if snapshot_at is not None else self._started_at)
        if ui_age >= STALE_AFTER_SECONDS and capture_error is None:
            issues[(None, "ui_snapshot_stale")] = {"age_seconds": ui_age}

        current = set(issues)
        for (slot, code), evidence in issues.items():
            if (slot, code) not in self._pipeline_issues:
                self.record("pipeline", code, code, slot=slot, evidence=evidence)
        for slot, code in self._pipeline_issues - current:
            self.record("pipeline", "issue_cleared", code, slot=slot)
        self._pipeline_issues = current
        with self._lock:
            self._pipeline = channels
            self._pipeline_at = now

    def _flush_history(self) -> None:
        with self._lock:
            pending = list(self._pending_history)
        if not pending:
            return
        try:
            rows = [(self._session["session_id"], self._session["pid"],
                     json.dumps(event, ensure_ascii=False, allow_nan=False)) for event in pending]
            with closing(sqlite3.connect(self.history_path, timeout=0.25)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, "
                           "session_id TEXT NOT NULL, pid INTEGER NOT NULL, payload TEXT NOT NULL)")
                db.executemany("INSERT INTO events(session_id, pid, payload) VALUES (?, ?, ?)", rows)
                db.execute("DELETE FROM events WHERE seq <= (SELECT seq FROM events "
                           "ORDER BY seq DESC LIMIT 1 OFFSET ?)", (HISTORY_LIMIT,))
        except (OSError, sqlite3.Error, ValueError) as exc:
            with self._lock:
                self._history_error = str(exc)[:512]
        else:
            with self._lock:
                self._history_error = None
                while self._pending_history and self._pending_history[0]["id"] <= pending[-1]["id"]:
                    self._pending_history.popleft()

    def status(self) -> dict:
        with self._lock:
            age = None if self._snapshot_time is None else time.monotonic() - self._snapshot_time
            pipeline_age = age_seconds(time.monotonic(), self._pipeline_at)
            return {**self._session, "sequence": self._snapshot_id, "captured_utc": self._captured_utc,
                    "age_seconds": None if age is None else round(age, 3),
                    "stale": age is None or age >= STALE_AFTER_SECONDS,
                    "capture_error": self._capture_error, "snapshot": self._snapshot,
                    "pipeline": {"age_seconds": pipeline_age,
                                 "stale": pipeline_age is None or pipeline_age >= STALE_AFTER_SECONDS,
                                 "stall_threshold_seconds": STALL_SECONDS, "channels": self._pipeline},
                    "history": {"url": self.history_url, "pending_events": len(self._pending_history),
                                "dropped_events": self._history_dropped, "write_error": self._history_error}}

    def events(self) -> dict:
        with self._lock:
            return {**self._session, "events": list(self._events)}

    def history(self) -> tuple[int, dict]:
        try:
            if not self.history_path.exists():
                rows = []
            else:
                uri = self.history_path.resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=0.25)) as db:
                    rows = db.execute("SELECT seq, session_id, pid, payload FROM events "
                                      "ORDER BY seq DESC LIMIT ?", (HISTORY_LIMIT,)).fetchall()
            events = [{**json.loads(payload), "history_id": seq, "session_id": session, "pid": pid}
                      for seq, session, pid, payload in reversed(rows)]
        except (OSError, sqlite3.Error, TypeError, ValueError):
            return 503, {"error": {"code": "history_unavailable"}}
        return 200, {**self._session, "limit": HISTORY_LIMIT, "events": events}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.record("app", "closed", "App diagnostics stopped")
        self._monitor_stop.set()
        self._monitor_thread.join(timeout=1.0)
        self._server.shutdown()
        self._server.server_close()
        if self.discovery_error is None:
            try:
                self.locator.unlink(missing_ok=True)
            except OSError:
                pass
