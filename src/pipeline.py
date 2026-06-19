"""Orchestrates capture -> detect -> (throttled) Gemma verify -> alert."""
from __future__ import annotations

import cv2

from .alerts import AlertManager
from .capture import Camera
from .detector import HeuristicDetector, YoloDetector
from .verifier import GemmaVerifier


class FirePipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        root = cfg._root

        # Stage 1/2 detectors
        self.heuristic = None
        if cfg.detector.heuristic.enabled:
            h = cfg.detector.heuristic
            self.heuristic = HeuristicDetector(
                min_fire_area_pct=h.min_fire_area_pct,
                motion_required=h.motion_required,
            )
        self.yolo = None
        if cfg.detector.yolo.enabled:
            y = cfg.detector.yolo
            self.yolo = YoloDetector(weights=str(root / y.weights), conf=y.conf)

        # Stage 3 verifier
        self.verifier = None
        if cfg.verifier.enabled:
            v = cfg.verifier
            self.verifier = GemmaVerifier(
                model=v.model, cooldown_sec=v.cooldown_sec,
                timeout_sec=v.timeout_sec,
            )

        self.alerts = AlertManager(
            root=root,
            save_snapshots=cfg.alerts.save_snapshots,
            snapshot_dir=cfg.alerts.snapshot_dir,
            log_file=cfg.alerts.log_file,
            sound=cfg.alerts.sound,
            cooldown_sec=cfg.alerts.cooldown_sec,
        )

    def _detect(self, frame):
        """Run available detectors; return the strongest candidate."""
        best = None
        for det in (self.heuristic, self.yolo):
            if det is None:
                continue
            d = det.detect(frame)
            if d.is_candidate and (best is None or d.score > best.score):
                best = d
        return best

    def run(self, state=None, stop_event=None):
        """Run the capture loop.

        state:      optional SharedState — published frames/alerts/status for
                    the web dashboard. When set, runs headless (no cv2 window).
        stop_event: optional threading.Event to break the loop cleanly.
        """
        cam_cfg = self.cfg.camera
        last_verdict = None
        model = self.verifier.model if self.verifier else None
        if state is not None:
            state.update_status(running=True, model=model)
        with Camera(cam_cfg.source, cam_cfg.width, cam_cfg.height,
                    cam_cfg.fps_limit) as cam:
            print("FireDetector running. Press 'q' in the window (or Ctrl-C) "
                  "to stop.")
            for frame in cam.frames():
                if stop_event is not None and stop_event.is_set():
                    break
                detection = self._detect(frame)

                # Only call the slow verifier when (a) there is a candidate,
                # (b) the verifier is off-cooldown, and (c) alert is off-cooldown.
                if (detection and self.verifier and self.verifier.ready()
                        and self.alerts.ready()):
                    verdict = self.verifier.verify(frame)
                    last_verdict = verdict
                    if verdict and verdict.is_fire and verdict.confidence >= 0.5:
                        record = self.alerts.fire(frame, verdict, detection)
                        if state is not None:
                            state.add_alert(record)

                self._draw(frame, detection, last_verdict)

                if state is not None:
                    state.update_status(
                        candidate=bool(detection),
                        score=detection.score if detection else 0.0,
                        detector=detection.source if detection else None,
                        fire=bool(last_verdict and last_verdict.is_fire),
                        severity=last_verdict.severity if last_verdict else "none",
                    )
                    ok, buf = cv2.imencode(
                        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok:
                        state.set_frame(bytes(buf))

                if self.cfg.display.show_window:
                    cv2.imshow(self.cfg.display.window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        if state is not None:
            state.update_status(running=False)
        if self.cfg.display.show_window:
            cv2.destroyAllWindows()

    @staticmethod
    def _draw(frame, detection, verdict):
        if detection:
            for (x, y, w, h) in detection.boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 165, 255), 2)
            cv2.putText(
                frame, f"candidate {detection.source} {detection.score:.2f}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        if verdict and verdict.is_fire:
            cv2.putText(
                frame, f"FIRE {verdict.severity} {verdict.confidence:.2f}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
