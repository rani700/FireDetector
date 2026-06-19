"""Thread-safe state shared between the pipeline thread and the web server.

Also acts as a tiny pub/sub hub: web clients subscribe() to receive events
(new alerts, status changes) the instant they happen, for Server-Sent Events.
"""
from __future__ import annotations

import queue
import threading
from collections import deque


class SharedState:
    def __init__(self, max_alerts=200):
        self._lock = threading.Lock()
        self._jpeg = None                       # latest annotated frame (bytes)
        self._alerts = deque(maxlen=max_alerts)  # newest first
        self._subscribers: set[queue.Queue] = set()
        # Tuple of fields that, when changed, warrant a status push (score
        # changes every frame, so it is deliberately excluded from the key).
        self._last_status_key = None
        self.status = {
            "running": False,
            "candidate": False,
            "score": 0.0,
            "detector": None,
            "fire": False,
            "severity": "none",
            "model": None,
        }

    # --- pub/sub (for SSE) ---
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=50)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        with self._lock:
            self._subscribers.discard(q)

    def _publish(self, event: dict):
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass  # slow client — drop this event rather than block

    # --- live frame ---
    def set_frame(self, jpeg_bytes: bytes):
        with self._lock:
            self._jpeg = jpeg_bytes

    def get_frame(self):
        with self._lock:
            return self._jpeg

    # --- alerts ---
    def add_alert(self, record: dict):
        with self._lock:
            self._alerts.appendleft(record)
        self._publish({"type": "alert", "alert": record})

    def get_alerts(self):
        with self._lock:
            return list(self._alerts)

    # --- status ---
    def update_status(self, **kw):
        with self._lock:
            self.status.update(kw)
            snapshot = dict(self.status)
            key = (snapshot["running"], snapshot["candidate"],
                   snapshot["fire"], snapshot["severity"], snapshot["detector"])
            changed = key != self._last_status_key
            if changed:
                self._last_status_key = key
        # Push a status event only on a meaningful change (not every frame).
        if changed:
            self._publish({"type": "status", "status": snapshot})

    def get_status(self):
        with self._lock:
            return dict(self.status)
