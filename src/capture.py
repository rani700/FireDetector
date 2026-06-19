"""Camera capture — wraps a webcam index or RTSP/HTTP URL as a frame iterator."""
from __future__ import annotations

import time

import cv2


class Camera:
    def __init__(self, source, width=1280, height=720, fps_limit=15):
        # cv2.VideoCapture accepts an int index or a stream URL string.
        self.source = source
        self.fps_limit = fps_limit
        self._min_interval = 1.0 / fps_limit if fps_limit else 0.0
        self._last_t = 0.0

        self.cap = cv2.VideoCapture(source)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera source: {source!r}. "
                "On macOS, grant camera permission to your terminal in "
                "System Settings > Privacy & Security > Camera."
            )

    def frames(self):
        """Yield BGR frames, throttled to fps_limit."""
        while True:
            ok, frame = self.cap.read()
            if not ok:
                # For files/streams this means EOF or a dropped connection.
                break
            # Throttle so the heavy stages aren't fed faster than needed.
            if self._min_interval:
                now = time.monotonic()
                wait = self._min_interval - (now - self._last_t)
                if wait > 0:
                    time.sleep(wait)
                self._last_t = time.monotonic()
            yield frame

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
