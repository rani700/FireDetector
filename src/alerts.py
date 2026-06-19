"""Alert sink — snapshot saving, logging, and a macOS beep, with cooldown."""
from __future__ import annotations

import datetime as _dt
import subprocess
import time
from pathlib import Path

import cv2


class AlertManager:
    def __init__(self, root: Path, save_snapshots=True, snapshot_dir="captures",
                 log_file="captures/alerts.log", sound=True, cooldown_sec=20):
        self.save_snapshots = save_snapshots
        self.snapshot_dir = root / snapshot_dir
        self.log_file = root / log_file
        self.sound = sound
        self.cooldown_sec = cooldown_sec
        self._last_alert = 0.0
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def ready(self) -> bool:
        return (time.monotonic() - self._last_alert) >= self.cooldown_sec

    def fire(self, frame_bgr, verdict, detection):
        """Raise a confirmed-fire alert. Returns the snapshot path (or None)."""
        self._last_alert = time.monotonic()
        ts = _dt.datetime.now()
        stamp = ts.strftime("%Y%m%d_%H%M%S")
        line = (
            f"{ts.isoformat(timespec='seconds')}  "
            f"FIRE severity={verdict.severity} "
            f"conf={verdict.confidence:.2f} "
            f"detector={detection.source}({detection.score:.2f}) :: "
            f"{verdict.description}"
        )
        print(f"\n🔥 ALERT  {line}\n")
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

        snap_path = None
        if self.save_snapshots:
            snap_path = self.snapshot_dir / f"fire_{stamp}.jpg"
            cv2.imwrite(str(snap_path), frame_bgr)

        if self.sound:
            self._beep()

        # Structured record for the dashboard / any downstream consumer.
        return {
            "time": ts.isoformat(timespec="seconds"),
            "severity": verdict.severity,
            "confidence": round(verdict.confidence, 2),
            "description": verdict.description,
            "detector": detection.source,
            "score": round(detection.score, 2),
            "snapshot": snap_path.name if snap_path else None,
        }

    @staticmethod
    def _beep():
        try:
            subprocess.Popen(
                ["afplay", "/System/Library/Sounds/Sosumi.aiff"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception:
            print("\a", end="", flush=True)  # terminal bell fallback
