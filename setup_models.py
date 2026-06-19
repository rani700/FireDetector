#!/usr/bin/env python3
"""One-time setup: ensure the local Gemma vision model is available in Ollama.

Run once *with* internet. After this, the system runs fully offline.
"""
import subprocess
import sys

MODEL = "gemma4:e2b"  # Gemma 4 edge variant (multimodal). Needs Ollama >= 0.30.


def main():
    print(f"Checking for Ollama model '{MODEL}'...")
    try:
        listed = subprocess.run(["ollama", "list"], capture_output=True,
                                text=True, check=True).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("Ollama not found. Install it from https://ollama.com first.",
              file=sys.stderr)
        sys.exit(1)

    if MODEL.split(":")[0] in listed:
        print(f"'{MODEL}' already present. Nothing to do.")
        return

    print(f"Pulling '{MODEL}' (~7.2 GB, one time)...")
    subprocess.run(["ollama", "pull", MODEL], check=True)
    print("Done. You can now run: python main.py")


if __name__ == "__main__":
    main()
