"""
robot.py - effects that make Piper's voice sound more robotic.

All of these are simple numpy maths on the audio Piper produces, so they cost
almost no CPU and no extra RAM. Each takes mono float32 audio and its sample
rate, and returns new audio.

Try them with:  python3 voice_lab.py --robot
"""

import numpy as np


def ring_mod(audio, rate, freq=50.0, mix=0.4):
    """Multiply the voice by a low tone: the classic sci-fi robot buzz.

    freq: tone in Hz (30-80 sounds robotic; higher gets bell-like)
    mix:  0 = off, 1 = full effect
    """
    t = np.arange(len(audio)) / rate
    carrier = np.sin(2 * np.pi * freq * t)
    return audio * ((1 - mix) + mix * carrier)


def metallic(audio, rate, delay_ms=7.0, feedback=0.5, mix=0.5):
    """A very short repeating echo, like talking through a metal tube."""
    d = max(1, int(rate * delay_ms / 1000))
    out = np.copy(audio)
    for i in range(d, len(out), d):          # y[n] = x[n] + feedback * y[n - d]
        end = min(i + d, len(out))
        out[i:end] += feedback * out[i - d:end - d]
    return (1 - mix) * audio + mix * out


def bitcrush(audio, rate, bits=6, hold=2):
    """Lower the audio resolution for a crunchy digital sound.

    bits: fewer = crunchier (16 is normal audio, 4 is very harsh)
    hold: keep every Nth sample and repeat it (more = more 'digital')
    """
    steps = 2 ** (bits - 1)
    out = np.round(audio * steps) / steps
    if hold > 1:
        out = np.repeat(out[::hold], hold)[:len(audio)]
    return out


def apply(audio, rate, settings):
    """Apply the effects named in settings (a dict), then match the original loudness.

    Example: {"metallic": {"mix": 0.3}, "ring_mod": {"mix": 0.2}}
    """
    if not settings:
        return audio
    peak = np.abs(audio).max() or 1.0
    out = audio.astype(np.float32)
    for name in ("metallic", "ring_mod", "bitcrush"):        # always in this order
        if name in settings:
            out = globals()[name](out, rate, **settings[name])
    return (out * (peak / (np.abs(out).max() or 1.0))).astype(np.float32)


# Piper settings for a flatter, more machine-like delivery.
# noise_scale: variation in the voice (default 0.667); noise_w_scale: variation
# in timing (default 0.8). Lower = more even and robotic.
FLAT = {"noise_scale": 0.3, "noise_w_scale": 0.2}
