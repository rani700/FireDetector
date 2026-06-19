"""Stage 3 — local Gemma vision confirmation via Ollama (fully offline).

When a detector flags a candidate, we send the frame (as JPEG bytes) to a
local Gemma 3 vision model and ask a strict yes/no plus a short description.
This is the slow stage, so the pipeline rate-limits calls via cooldown_sec.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import cv2

PROMPT = (
    "You are a fire-safety vision sensor. Look at this image and decide if "
    "there is ACTUAL fire or dangerous smoke present (not a sunset, lamp, "
    "screen, reflection, or orange object).\n"
    "Respond ONLY with compact JSON, no markdown:\n"
    '{"fire": true/false, "smoke": true/false, "confidence": 0.0-1.0, '
    '"severity": "none|low|medium|high", "description": "<one short sentence>"}'
)


@dataclass
class Verdict:
    fire: bool
    smoke: bool
    confidence: float
    severity: str
    description: str
    raw: str = ""

    @property
    def is_fire(self) -> bool:
        return bool(self.fire or self.smoke)


class GemmaVerifier:
    def __init__(self, model="gemma3:4b", cooldown_sec=8, timeout_sec=30):
        import ollama  # local client; talks to the Ollama daemon on localhost
        self._ollama = ollama
        self.model = model
        self.cooldown_sec = cooldown_sec
        self.timeout_sec = timeout_sec
        self._last_call = 0.0

    def ready(self) -> bool:
        """True if enough time has passed since the last (slow) call."""
        return (time.monotonic() - self._last_call) >= self.cooldown_sec

    def verify(self, frame_bgr) -> Verdict | None:
        """Run Gemma on a frame. Returns None if the model errors out."""
        self._last_call = time.monotonic()
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        try:
            resp = self._ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": PROMPT,
                           "images": [bytes(buf)]}],
                options={"temperature": 0.0},
            )
        except Exception as e:  # daemon down, model missing, etc.
            print(f"[verifier] Gemma call failed: {e}")
            return None
        text = resp.get("message", {}).get("content", "").strip()
        return self._parse(text)

    @staticmethod
    def _parse(text: str) -> Verdict:
        # Tolerate code fences / stray prose around the JSON.
        start, end = text.find("{"), text.rfind("}")
        data = {}
        if start != -1 and end != -1:
            try:
                data = json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        return Verdict(
            fire=bool(data.get("fire", False)),
            smoke=bool(data.get("smoke", False)),
            confidence=float(data.get("confidence", 0.0) or 0.0),
            severity=str(data.get("severity", "none")),
            description=str(data.get("description", "")) or "(no description)",
            raw=text,
        )
