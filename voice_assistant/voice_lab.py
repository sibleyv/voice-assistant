#!/usr/bin/env python3
"""
voice_lab.py - listen to different Piper voices for Jinx.

  python3 voice_lab.py            # play every voice, one after another
  python3 voice_lab.py 3          # play only voice number 3
  python3 voice_lab.py 3 5        # play voices 3 and 5
  python3 voice_lab.py --list     # just list the voices
  python3 voice_lab.py 3 --text "Say something else."

Robot effects (see robot.py), on voice 5 unless you pick another with --voice:
  python3 voice_lab.py --robot          # play every effect preset
  python3 voice_lab.py --robot 4 6      # play presets 4 and 6

Each sample is also saved in samples/voices/ so you can replay it with:
  aplay samples/voices/<name>.wav
"""

import argparse
import os
import time
import warnings
import wave

warnings.filterwarnings("ignore", message="A NumPy version")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE_DIR = os.path.join(HERE, "voices")
OUT_DIR = os.path.join(HERE, "samples", "voices")
SPEAKER_RATE = 48000       # the AB13X speakers only accept 48 kHz stereo

# (number shown to you, file name, speaker id for multi-speaker voices, description)
VOICES = [
    (1, "en_US-lessac-medium", None, "current voice (American), for comparison"),
    (2, "en_GB-cori-medium", None, "Cori, English"),
    (3, "en_GB-cori-high", None, "Cori, English, higher quality (slower)"),
    (4, "en_GB-jenny_dioco-medium", None, "Jenny, English"),
    (5, "en_GB-southern_english_female-low", None, "Southern English, lower quality"),
    (6, "en_GB-alba-medium", None, "Alba, Scottish"),
    (7, "en_GB-semaine-medium", 0, "Semaine: Prudence"),
    (8, "en_GB-semaine-medium", 3, "Semaine: Poppy"),
]

# Robot presets: (number, description, Piper delivery settings, effects for robot.apply)
# Round 1 (Nov 19): flat delivery and light metallic were too subtle to hear; the
# ring "buzz" at low strength and the crunch on its own were disliked; the strong
# preset (now 1) sounded best but too much. Round 2 tones that one down.
STRONG = {"metallic": {"delay_ms": 5, "feedback": 0.6, "mix": 0.6},
          "ring_mod": {"freq": 40, "mix": 0.8}, "bitcrush": {"bits": 6, "hold": 2}}
VERY_FLAT = {"noise_scale": 0.0, "noise_w_scale": 0.0}
ROBOT_PRESETS = [
    (1, "round 1's no. 8, for comparison (too much)", "flat", STRONG),
    (2, "same, without the buzz", "flat",
     {"metallic": STRONG["metallic"], "bitcrush": STRONG["bitcrush"]}),
    (3, "same, without buzz or crunch: strong metallic only", "flat",
     {"metallic": STRONG["metallic"]}),
    (4, "strong metallic, very flat delivery", "very flat",
     {"metallic": STRONG["metallic"]}),
    (5, "no. 1 at two-thirds strength", "flat",
     {"metallic": {"delay_ms": 5, "feedback": 0.5, "mix": 0.5},
      "ring_mod": {"freq": 40, "mix": 0.55}, "bitcrush": {"bits": 7, "hold": 2}}),
    (6, "no. 1 at half strength", "flat",
     {"metallic": {"delay_ms": 5, "feedback": 0.45, "mix": 0.4},
      "ring_mod": {"freq": 40, "mix": 0.4}, "bitcrush": {"bits": 8, "hold": 1}}),
    (7, "metallic + a high ring (more 'metal' than buzz)", "flat",
     {"metallic": STRONG["metallic"], "ring_mod": {"freq": 110, "mix": 0.3}}),
    (8, "plain voice, very flat delivery only", "very flat", {}),
]
DELIVERY = {"normal": {}, "flat": None, "very flat": VERY_FLAT}   # "flat" = robot.FLAT

SAMPLE_TEXT = ("Hello, I'm Jinx, your desk assistant. It's fifty two degrees in London "
               "right now, and your pasta timer has three minutes left.")


def synthesize(name, speaker_id, text, **piper_settings):
    """Return (audio as float32 at the voice's own rate, rate, seconds it took)."""
    from piper import PiperVoice, SynthesisConfig
    voice = PiperVoice.load(os.path.join(VOICE_DIR, name + ".onnx"))
    start = time.time()
    chunks = list(voice.synthesize(text, SynthesisConfig(speaker_id=speaker_id, **piper_settings)))
    audio = np.concatenate([c.audio_float_array for c in chunks])
    return audio, chunks[0].sample_rate, time.time() - start


def save_wav(path, audio, rate):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def play(audio, rate, device):
    import sounddevice as sd
    import torch
    import torchaudio.functional as F
    audio = F.resample(torch.from_numpy(audio), rate, SPEAKER_RATE).numpy()
    sd.play(np.repeat(audio[:, None], 2, axis=1), SPEAKER_RATE, device=device, blocking=True)


def main():
    p = argparse.ArgumentParser(description="Listen to Piper voices")
    p.add_argument("numbers", nargs="*", type=int, help="voice numbers to play (default: all)")
    p.add_argument("--list", action="store_true", help="list the voices and exit")
    p.add_argument("--text", default=SAMPLE_TEXT, help="what to say")
    p.add_argument("--speakers", default="AB13X", help="speaker name (part of it)")
    p.add_argument("--robot", action="store_true", help="numbers are robot presets, not voices")
    p.add_argument("--voice", type=int, default=5, help="voice number for --robot (default 5)")
    args = p.parse_args()

    if args.list:
        for num, name, spk, desc in VOICES:
            print(f"{num}. {desc:45} ({name})")
        print("\nRobot presets (--robot):")
        for num, desc, _, _ in ROBOT_PRESETS:
            print(f"{num}. {desc}")
        return

    import sounddevice as sd
    from listen import find_device
    device = find_device(sd, args.speakers, kind="output")

    if args.robot:
        import robot
        _, name, spk, vdesc = next(v for v in VOICES if v[0] == args.voice)
        print(f"Voice {args.voice}: {vdesc}")
        for num, desc, delivery, effects in ROBOT_PRESETS:
            if args.numbers and num not in args.numbers:
                continue
            print(f"\nRobot preset {num}: {desc}")
            piper_settings = DELIVERY[delivery] if DELIVERY[delivery] is not None else robot.FLAT
            audio, rate, _ = synthesize(name, spk, args.text, **piper_settings)
            audio = robot.apply(audio, rate, effects)
            save_wav(os.path.join(OUT_DIR, f"robot-{num}.wav"), audio, rate)
            play(audio, rate, device)
            time.sleep(0.7)
        return

    chosen = [v for v in VOICES if not args.numbers or v[0] in args.numbers]
    for num, name, spk, desc in chosen:
        print(f"\n{num}. {desc}  ({name})")
        audio, rate, took = synthesize(name, spk, args.text)
        length = len(audio) / rate
        print(f"   made {length:.1f} s of speech in {took:.2f} s "
              f"({'fast enough' if took < length else 'SLOWER than real time'})")
        save_wav(os.path.join(OUT_DIR, f"{num}-{name}{'' if spk is None else '-' + str(spk)}.wav"),
                 audio, rate)
        play(audio, rate, device)
        time.sleep(0.7)


if __name__ == "__main__":
    main()
