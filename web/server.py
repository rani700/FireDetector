#!/usr/bin/env python3
"""Local web dashboard for FireDetector.

Runs the detection pipeline in a background thread and serves:
  /                live dashboard (feed + alerts)
  /video_feed      MJPEG stream of the annotated camera feed
  /api/alerts      JSON list of confirmed-fire alerts (newest first)
  /api/status      JSON pipeline status
  /captures/<f>    saved alert snapshot images

Everything stays local — no internet required.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

from flask import (Flask, Response, jsonify, render_template,
                   send_from_directory)

# Allow `python web/server.py` from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config          # noqa: E402
from src.pipeline import FirePipeline        # noqa: E402
from src.state import SharedState            # noqa: E402

app = Flask(__name__)
STATE = SharedState()
CFG = None
_STOP = threading.Event()

# A neutral placeholder until the first real frame is published.
_PLACEHOLDER = (
    b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
)


def _pipeline_thread():
    try:
        FirePipeline(CFG).run(state=STATE, stop_event=_STOP)
    except Exception as e:  # surface camera/model errors to the console
        print(f"[pipeline] stopped: {e}")
        STATE.update_status(running=False, error=str(e))


def _mjpeg():
    boundary = b"--frame"
    while True:
        frame = STATE.get_frame() or _PLACEHOLDER
        yield (boundary + b"\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(1 / 15)  # ~15 fps stream


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(_mjpeg(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/alerts")
def api_alerts():
    return jsonify(STATE.get_alerts())


@app.route("/api/stream")
def api_stream():
    """Server-Sent Events: push alerts/status changes the instant they occur."""
    def gen():
        q = STATE.subscribe()
        # Prime the client with the current status so the UI is correct at once.
        yield f"data: {json.dumps({'type': 'status', 'status': STATE.get_status()})}\n\n"
        try:
            while True:
                try:
                    event = q.get(timeout=15)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"   # comment line keeps the conn alive
        finally:
            STATE.unsubscribe(q)

    return Response(gen(), mimetype="text/event-stream", headers={
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",   # disable proxy buffering if present
    })


@app.route("/api/status")
def api_status():
    return jsonify(STATE.get_status())


@app.route("/captures/<path:filename>")
def captures(filename):
    snap_dir = CFG._root / CFG.alerts.snapshot_dir
    return send_from_directory(snap_dir, filename)


def main():
    global CFG
    ap = argparse.ArgumentParser(description="FireDetector web dashboard")
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None,
                    help="camera index or RTSP/HTTP URL (overrides config)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    CFG = load_config(args.config)
    if args.source is not None:
        CFG.camera.source = (int(args.source) if args.source.isdigit()
                             else args.source)
    CFG.display.show_window = False  # web is the display now

    threading.Thread(target=_pipeline_thread, daemon=True).start()

    print(f"\n  Dashboard:  http://{args.host}:{args.port}\n")
    # threaded=True so the MJPEG stream doesn't block the API routes.
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
