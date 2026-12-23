"""Synthesizes this directory's .wav sound effects from scratch (plain sine/
noise synthesis via numpy) rather than bundling licensed audio -- re-run this
to regenerate them after tweaking a shape below. Each is mono 16-bit PCM at
SAMPLE_RATE.

    python3 tla/rendering/assets/sfx/generate_sfx.py
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
_OUT_DIR = Path(__file__).parent


def _write_wav(name: str, samples: np.ndarray) -> None:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype("<i2")
    path = _OUT_DIR / f"{name}.wav"
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def _t(seconds: float) -> np.ndarray:
    return np.linspace(0, seconds, int(SAMPLE_RATE * seconds), endpoint=False)


def _attack() -> np.ndarray:
    """A short cannon-fire thump: a fast-decaying low sine (the report)
    layered with a burst of filtered noise (the crack)."""
    t = _t(0.28)
    thump = np.sin(2 * np.pi * 95 * t) * np.exp(-t * 18)
    noise = np.random.default_rng(1).uniform(-1, 1, t.shape) * np.exp(-t * 30)
    # Crude one-pole low-pass on the noise so it reads as a crack, not hiss.
    alpha = 0.2
    for i in range(1, len(noise)):
        noise[i] = alpha * noise[i] + (1 - alpha) * noise[i - 1]
    return 0.8 * thump + 0.5 * noise


def _sink() -> np.ndarray:
    """A descending sweep (the hull going under) with a bit of bubbly
    texture, fading out over three quarters of a second."""
    t = _t(0.75)
    freq = 420 * np.exp(-t * 2.2) + 60
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    tone = np.sin(phase)
    bubble = np.random.default_rng(2).uniform(-1, 1, t.shape)
    alpha = 0.08
    for i in range(1, len(bubble)):
        bubble[i] = alpha * bubble[i] + (1 - alpha) * bubble[i - 1]
    envelope = np.exp(-t * 2.0)
    return envelope * (0.9 * tone + 0.4 * bubble)


def _your_turn() -> np.ndarray:
    """A friendly two-note chime (E5 then G5), each note a few harmonics
    of a sine with a quick bell-like decay."""

    def note(freq: float, start: float, duration: float) -> np.ndarray:
        t = _t(duration)
        tone = (
            np.sin(2 * np.pi * freq * t)
            + 0.5 * np.sin(2 * np.pi * freq * 2 * t)
            + 0.25 * np.sin(2 * np.pi * freq * 3 * t)
        )
        return tone * np.exp(-t * 6) * 0.5, start

    total = _t(0.6)
    out = np.zeros_like(total)
    for freq, start, duration in [(659.25, 0.0, 0.4), (783.99, 0.12, 0.45)]:
        samples, offset = note(freq, start, duration)
        start_i = int(offset * SAMPLE_RATE)
        end_i = start_i + len(samples)
        if end_i > len(out):
            out = np.pad(out, (0, end_i - len(out)))
        out[start_i:end_i] += samples
    return out


def main() -> None:
    _write_wav("attack", _attack())
    _write_wav("sink", _sink())
    _write_wav("your_turn", _your_turn())


if __name__ == "__main__":
    main()
