#!/usr/bin/env python3
"""Test the detect + Gemma-verify stages on a single image (no camera needed).

Usage:
    python test_image.py path/to/photo.jpg
"""
import sys

import cv2

from src.config import load_config
from src.detector import HeuristicDetector
from src.verifier import GemmaVerifier


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_image.py <image_path>")
        sys.exit(1)

    img = cv2.imread(sys.argv[1])
    if img is None:
        print(f"Could not read image: {sys.argv[1]}")
        sys.exit(1)

    cfg = load_config()

    # Stage 1 (no motion gate on a still image).
    det = HeuristicDetector(
        min_fire_area_pct=cfg.detector.heuristic.min_fire_area_pct,
        motion_required=False,
    ).detect(img)
    print(f"[heuristic] candidate={det.is_candidate} score={det.score} "
          f"area={det.area_pct}% boxes={len(det.boxes)}")

    # Stage 3 — always run Gemma here so you can see its judgement.
    print(f"[gemma] asking {cfg.verifier.model} ...")
    verdict = GemmaVerifier(model=cfg.verifier.model, cooldown_sec=0).verify(img)
    if verdict is None:
        print("[gemma] no response (is `ollama` running and model pulled?)")
        return
    print(f"[gemma] fire={verdict.fire} smoke={verdict.smoke} "
          f"conf={verdict.confidence} severity={verdict.severity}")
    print(f"[gemma] {verdict.description}")


if __name__ == "__main__":
    main()
