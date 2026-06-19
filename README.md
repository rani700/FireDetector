# 🔥 FireDetector — Offline Edge Fire Detection

Real-time fire & smoke detection from a live camera, running **fully offline**
on edge hardware (developed on Apple Silicon / M4). No cloud, no internet at
runtime. A local **Gemma 4 vision** model (`gemma4:e2b`, edge variant) confirms
alerts and writes the warning text.

## How it works — 3-stage pipeline

```
  Camera ──▶ Stage 1: Heuristic     ──▶ Stage 3: Gemma 4 vision  ──▶ Alert
 (webcam/   (fire colour + motion,      (local, via Ollama;          (snapshot,
  RTSP)      every frame, ~realtime)     confirms real fire &         log, beep)
             Stage 2: YOLO (optional)    rejects false alarms)
```

- **Stage 1 — Heuristic (always on):** flags fire-coloured, flickering pixels
  with OpenCV. Cheap, runs every frame, no model download. Tuned for *recall*.
- **Stage 2 — YOLO (optional):** drop in a fire/smoke-trained YOLO `.pt` for
  higher precision. Enable in `config.yaml` + `pip install ultralytics`.
- **Stage 3 — Gemma 4 vision (the smart confirmer):** only runs on candidate
  frames (rate-limited). Decides whether it's *actually* fire vs. a sunset,
  lamp, or orange object, and produces a JSON verdict + description. Uses
  `gemma4:e2b`, Google's edge-optimized multimodal variant (needs Ollama
  ≥ 0.30). Swap the model in `config.yaml` (`verifier.model`) — e.g. back to
  `gemma3:4b`, or up to `gemma4:e4b`/`gemma4:12b` for more accuracy.

The verifier is the slow stage, so it's throttled by `verifier.cooldown_sec`.
Stage 1 is what keeps the system real-time.

## Setup (one time, needs internet)

```bash
cd FireDetector
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python setup_models.py        # pulls gemma4:e2b into Ollama (~7.2 GB)
```

Make sure the Ollama app/daemon is running (`ollama serve` or the menu-bar app),
and that it's **Ollama ≥ 0.30** (Gemma 4 requires it).

## Run

```bash
python main.py                     # default webcam (source 0)
python main.py --source 0          # pick a webcam
python main.py --source "rtsp://user:pass@192.168.1.50:554/stream1"
python main.py --no-window         # headless (e.g. on a server/edge box)
```

Press **q** in the preview window (or Ctrl-C) to stop. Confirmed fires are
saved to `captures/` and logged to `captures/alerts.log`.

> **macOS camera permission:** the first run will prompt, or grant it under
> System Settings → Privacy & Security → Camera for your terminal app.

## Web dashboard

A local dashboard shows the **live annotated feed** and an **auto-updating
alerts panel** (with snapshots). Served from your machine — no internet.

```bash
python web/server.py                 # default webcam, http://127.0.0.1:8000
python web/server.py --source 0 --port 8000
python web/server.py --source "rtsp://user:pass@192.168.1.50:554/stream1"
python web/server.py --source test_clip.mp4   # demo on the sample clip
```

Then open **http://127.0.0.1:8000**. The pipeline runs in a background thread,
the camera streams via MJPEG, and **alerts arrive instantly over Server-Sent
Events** (no polling) — the page beeps, flashes a red banner, and raises a
desktop notification the moment fire is confirmed.

Endpoints: `/` (dashboard) · `/video_feed` (MJPEG) · `/api/stream` (SSE) ·
`/api/status` · `/api/alerts` · `/captures/<file>` (snapshots).

## Test without real fire

Point the still-image tester at any photo to see the heuristic + Gemma verdict:

```bash
python test_image.py some_fire_photo.jpg
```

## Configuration

Everything is in [`config.yaml`](config.yaml): camera source/resolution,
heuristic sensitivity, optional YOLO weights, the Gemma model name and
cooldowns, snapshot/log/sound options, and the preview window.

## Project layout

```
main.py            entry point / CLI
setup_models.py    one-time Gemma pull
test_image.py      single-image tester
config.yaml        all settings
src/
  capture.py       camera (webcam index or RTSP/HTTP URL)
  detector.py      Stage 1 heuristic + Stage 2 YOLO
  verifier.py      Stage 3 local Gemma vision (Ollama)
  alerts.py        snapshots, logging, beep, cooldown
  pipeline.py      orchestration
```

## Going further

- **Better precision:** train/obtain a fire-smoke YOLO model (e.g. on the
  D-Fire dataset), set `detector.yolo.enabled: true` and point `weights` at it.
- **Deploy to a Pi/Jetson:** the heuristic + alerts run anywhere OpenCV does;
  on a Jetson you can run YOLO on the GPU and a small Gemma for confirmation.
- **Notifications:** extend `alerts.py` to push to a local siren relay, MQTT,
  or a buzzer GPIO pin — all without internet.
```
