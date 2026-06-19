#!/usr/bin/env python3
"""FireDetector entry point.

Usage:
    python main.py                      # use config.yaml defaults
    python main.py --source 0           # override camera source
    python main.py --source rtsp://...  # use an IP camera
    python main.py --config other.yaml
"""
from __future__ import annotations

import argparse
import sys

from src.config import load_config
from src.pipeline import FirePipeline


def main():
    ap = argparse.ArgumentParser(description="Offline edge fire detection")
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--source", default=None,
                    help="camera index (e.g. 0) or RTSP/HTTP URL")
    ap.add_argument("--no-window", action="store_true",
                    help="run headless (no preview window)")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.source is not None:
        # Numeric string -> webcam index; otherwise treat as a URL.
        cfg.camera.source = int(args.source) if args.source.isdigit() else args.source
    if args.no_window:
        cfg.display.show_window = False

    try:
        FirePipeline(cfg).run()
    except KeyboardInterrupt:
        print("\nStopped.")
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
