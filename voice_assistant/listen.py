#!/usr/bin/env python3
"""
listen.py - live speech-to-text with Whisper on the Jetson GPU.

How it works:
  1. The microphone callback ONLY copies audio into a queue.
     (The old scripts ran Whisper inside the callback. That blocked the
     audio stream and caused the "input overflow" messages.)
  2. The main loop pulls audio from the queue and measures its loudness
     to decide when you start talking and when you've stopped.
  3. Each complete phrase is sent to Whisper (on the GPU) and printed.

This file is also used as a library by assistant.py
(it imports Microphone, load_whisper, phrases and transcribe from here).

Usage:
  python3 listen.py                       # listen on the USB mic
  python3 listen.py --list-devices        # show microphones
  python3 listen.py --file samples/test.wav   # test without a mic
  python3 listen.py --model base --cpu    # smaller model, CPU only
"""

import argparse
import os
import queue
import re
import sys
import threading
import time
import warnings
import wave
from collections import deque

# Harmless: the system scipy complains about numpy 2.x when Whisper imports it.
warnings.filterwarnings("ignore", message="A NumPy version")

import numpy as np

WHISPER_RATE = 16000      # Whisper expects 16 kHz mono audio
BLOCK_SECONDS = 0.03      # analyze audio in 30 ms blocks

# Backup filter: phrases Whisper makes up from noise (learned from the ends of
# YouTube videos) that Vince would never say to Jinx. The main noise check is the
# no_speech_prob test in transcribe(). Compared without punctuation or capitals.
HALLUCINATIONS = {
    "", "thanks for watching", "thank you for watching", "thank you so much for watching",
    "thanks for watching and see you next time", "please subscribe",
    "like and subscribe", "subscribe to my channel",
}
# Also ignore anything that starts like a subtitle credit ("Subtitles by ...").
CREDITS = re.compile(r"^(subtitles|captions|transcribed|transcription|translated) by\b")


def is_hallucination(text):
    plain = re.sub(r"[^\w\s']", "", text.lower()).strip()
    plain = re.sub(r"\s+", " ", plain)
    return plain in HALLUCINATIONS or bool(CREDITS.match(plain))


def add_listen_args(p):
    """Command-line options shared by listen.py and assistant.py."""
    p.add_argument("--device", default="USB PnP",
                   help="mic name (part of it) or index number (default: 'USB PnP')")
    p.add_argument("--model", default="small", help="Whisper model: tiny, base, small")
    p.add_argument("--cpu", action="store_true", help="run Whisper on the CPU")
    p.add_argument("--file", help="read a .wav file instead of the mic (for testing)")
    p.add_argument("--silence", type=float, default=0.8,
                   help="seconds of quiet that end a phrase (default 0.8)")
    p.add_argument("--sensitivity", type=float, default=3.0,
                   help="speech must be this many times louder than background noise (default 3)")
    p.add_argument("--debug", action="store_true", help="print loudness levels")
    p.add_argument("--wake-word", default="wakewords/hey_jinx.onnx",
                   help="LiveKit .onnx model path, or an openWakeWord model name (e.g. hey_jarvis), "
                        "or 'none' to always listen (default: wakewords/hey_jinx.onnx; "
                        "'none' when using --file)")
    p.add_argument("--wake-threshold", type=float, default=0.35,
                   help="wake word score needed, 0-1 (default 0.35: Vince's voice scores 0.50-0.72)")
    p.add_argument("--awake-seconds", type=float, default=15,
                   help="stay awake this long after the wake word or a reply (default 15)")


# ---------------------------------------------------------------- audio input

def find_device(sd, wanted, kind="input"):
    """Return the index of the device matching a name or number."""
    if str(wanted).isdigit():
        return int(wanted)
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if wanted.lower() in d["name"].lower() and d[key] > 0:
            return i
    return None


def list_devices():
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"{i:3d}  {d['name']}  (default rate {int(d['default_samplerate'])} Hz)")


def pick_sample_rate(sd, device):
    """Use 16 kHz if the mic supports it, otherwise its own default rate."""
    for rate in (WHISPER_RATE, 48000, 44100):
        try:
            sd.check_input_settings(device=device, channels=1, samplerate=rate, dtype="float32")
            return rate
        except Exception:
            pass
    return int(sd.query_devices(device)["default_samplerate"])


class Microphone:
    """Mic (or test .wav file) that delivers 30 ms blocks through a queue.

    Call mute() while the assistant is talking so it doesn't hear itself,
    and unmute() afterwards (which also throws away anything queued).
    """

    def __init__(self, device="USB PnP", file=None):
        self.q = queue.Queue()
        self.overflows = 0
        self.muted = threading.Event()
        self.unmuted_at = 0.0     # when the mic last came back on (end of a reply)
        self.wake_q = None        # set by WakeWord.start(): gets every block, even when muted
        self.stream = None
        if file:
            self.rate = self._start_file(file)
        else:
            self.rate = self._start_mic(device)

    def _start_mic(self, wanted):
        import sounddevice as sd
        device = find_device(sd, wanted)
        if device is None:
            sys.exit(f"Microphone matching '{wanted}' not found. "
                     "Is it plugged in? Try: python3 listen.py --list-devices")
        rate = pick_sample_rate(sd, device)

        def callback(indata, frames, time_info, status):
            # Keep this tiny: copy the audio and return immediately.
            if status.input_overflow:
                self.overflows += 1
            if self.wake_q is not None:
                self.wake_q.put(indata[:, 0].copy())
            if not self.muted.is_set():
                self.q.put(indata[:, 0].copy())

        self.stream = sd.InputStream(device=device, channels=1, samplerate=rate, dtype="float32",
                                     blocksize=int(rate * BLOCK_SECONDS), callback=callback)
        self.stream.start()
        print(f"Microphone: {sd.query_devices(device)['name']} at {rate} Hz")
        return rate

    def _start_file(self, path):
        """Play a .wav file into the queue at real-time speed, like a mic would."""
        with wave.open(path) as w:
            rate, channels = w.getframerate(), w.getnchannels()
            raw = w.readframes(w.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            audio = audio.reshape(-1, channels)[:, 0]
        # add 2 s of near-silence at the end so the last phrase gets finished
        audio = np.concatenate([audio, np.random.normal(0, 1e-4, rate * 2).astype(np.float32)])
        block = int(rate * BLOCK_SECONDS)

        def feeder():
            for i in range(0, len(audio), block):
                self.q.put(audio[i:i + block])
                time.sleep(BLOCK_SECONDS)
            self.q.put(None)  # signals "end of file"

        threading.Thread(target=feeder, daemon=True).start()
        print(f"Reading file: {path} ({len(audio) / rate:.1f} s at {rate} Hz)")
        return rate

    def mute(self):
        self.muted.set()

    def unmute(self):
        self._drain()
        self.unmuted_at = time.time()
        self.muted.clear()

    def _drain(self):
        """Throw away queued audio, but keep the end-of-file marker (None)."""
        try:
            while True:
                if self.q.get_nowait() is None:
                    self.q.put(None)
                    return
        except queue.Empty:
            pass

    def close(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()


def to_16k(audio, rate):
    """Resample audio to 16 kHz for Whisper."""
    if rate == WHISPER_RATE:
        return audio
    # torchaudio, not scipy: the system scipy (1.8) is incompatible with numpy 2.x
    import torch
    import torchaudio.functional as F
    return F.resample(torch.from_numpy(audio), rate, WHISPER_RATE).numpy()


def phrases(mic, silence=0.8, sensitivity=3.0, debug=False, wake=None, awake_seconds=15):
    """Yield one 16 kHz numpy array per spoken phrase.

    Detects speech by loudness: starts recording when the sound gets clearly
    louder than the background, and stops after `silence` seconds of quiet.

    With a wake word (wake.WakeWord, already start()ed on this mic), a phrase is
    only passed on if the wake word was said in it, or if it started while awake:
    within `awake_seconds` of the wake word or of the mic coming back on after a
    reply. Everything else is dropped before Whisper (room noise costs no GPU time).
    """
    blocks_per_sec = 1 / BLOCK_SECONDS
    silence_blocks = int(silence * blocks_per_sec)
    preroll = deque(maxlen=int(0.3 * blocks_per_sec))   # keep 0.3 s before speech starts
    max_phrase_blocks = int(15 * blocks_per_sec)         # force a cut after 15 s

    print("Calibrating background noise (stay quiet for 1 second)...")
    calib = []
    while len(calib) < blocks_per_sec:
        block = mic.q.get()
        if block is None:
            return
        calib.append(np.sqrt(np.mean(block ** 2)))
    noise = max(float(np.median(calib)), 1e-4)
    print(f"Background noise level: {noise:.4f}. Listening... (Ctrl+C to stop)")

    phrase, quiet_count, speaking = [], 0, False
    keep = True                # pass the current phrase on to Whisper?
    started_at, was_awake = 0.0, False
    while True:
        block = mic.q.get()
        if block is None:          # end of test file
            return
        level = float(np.sqrt(np.mean(block ** 2)))
        loud = level > noise * sensitivity
        if debug:
            print(f"level {level:.4f}  noise {noise:.4f}  {'SPEECH' if loud else ''}")

        awake = True
        if wake:
            awake = time.time() - max(wake.last, mic.unmuted_at) < awake_seconds
            if was_awake and not awake and not speaking:
                print("  (asleep: waiting for the wake word)", flush=True)
            was_awake = awake

        if not speaking:
            preroll.append(block)
            if loud:
                speaking, phrase, quiet_count = True, list(preroll), 0
                keep, started_at = awake, time.time()
            else:
                # slowly track the background noise level
                noise = 0.95 * noise + 0.05 * max(level, 1e-4)
            continue

        phrase.append(block)
        quiet_count = 0 if loud else quiet_count + 1
        if quiet_count < silence_blocks and len(phrase) < max_phrase_blocks:
            continue

        # ---- phrase finished
        speaking = False
        preroll.clear()
        if len(phrase) - quiet_count < 0.3 * blocks_per_sec:   # too short: a click or bump
            continue
        if wake and wake.last >= started_at:   # the wake word was said in this phrase
            keep = True
        if not keep:               # asleep and no wake word: not for us
            if debug:
                print("  (asleep: phrase dropped)")
            continue
        yield to_16k(np.concatenate(phrase), mic.rate)


# ---------------------------------------------------------------- whisper

def load_whisper(model_name="small", cpu=False):
    """Load Whisper. On the GPU the weights are stored in 16-bit (half the memory)."""
    import torch
    import whisper
    from whisper.model import Whisper, ModelDimensions

    device = "cuda" if (torch.cuda.is_available() and not cpu) else "cpu"
    print(f"Loading Whisper '{model_name}' on {device.upper()}...", flush=True)
    t = time.time()
    if device == "cuda":
        # Build the model directly in fp16: ~0.57 GB of GPU memory instead of ~1.47 GB.
        path = os.path.expanduser(f"~/.cache/whisper/{model_name}.pt")
        if not os.path.exists(path):
            whisper.load_model(model_name, device="cpu")   # downloads it once
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = Whisper(ModelDimensions(**ck["dims"])).half()
        model.load_state_dict(ck["model_state_dict"])
        del ck
        for m in model.modules():          # Whisper runs LayerNorm in fp32
            if isinstance(m, torch.nn.LayerNorm):
                m.float()
        model = model.to("cuda")
    else:
        model = whisper.load_model(model_name, device="cpu")
    # Warm-up: the first GPU run is slow, so do it now on 1 s of silence.
    model.transcribe(np.zeros(WHISPER_RATE, dtype=np.float32), language="en",
                     fp16=(device == "cuda"))
    print(f"Whisper ready in {time.time() - t:.1f} s")
    return model, device


# Words Whisper should expect. Without this it heard "Jinx" as "James" (Nov 19).
# Add other names it gets wrong here.
WHISPER_HINT = "Hey Jinx. Vince."


def transcribe(model, device, audio):
    result = model.transcribe(
        audio,
        language="en",
        fp16=(device == "cuda"),           # half precision is faster on the GPU
        condition_on_previous_text=False,  # stops Whisper repeating itself
        initial_prompt=WHISPER_HINT,
    )
    text = result["text"].strip()
    # On near-silence Whisper sometimes "hears" the hint itself: throw that away.
    if WHISPER_HINT.lower().strip(" .") in text.lower():
        return ""
    segs = result.get("segments", [])
    # Whisper's own guess that the audio had no speech in it. Measured Nov 19 with
    # the hint on: room noise 0.75-0.87, real speech 0.002-0.26.
    if segs and all(s["no_speech_prob"] > 0.6 for s in segs):
        print(f"  (ignored: background noise, Whisper guessed \"{text}\")")
        return ""
    if is_hallucination(text):
        if text:
            print(f"  (ignored: Whisper heard \"{text}\" in background noise)")
        return ""
    return text


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Live Whisper speech-to-text")
    add_listen_args(p)
    p.add_argument("--list-devices", action="store_true", help="list microphones and exit")
    args = p.parse_args()
    if args.list_devices:
        list_devices()
        return

    model, device = load_whisper(args.model, args.cpu)
    mic = Microphone(args.device, args.file)
    try:
        for audio in phrases(mic, args.silence, args.sensitivity, args.debug):
            t = time.time()
            text = transcribe(model, device, audio)
            if text:
                print(f"You said: {text}   [{len(audio) / WHISPER_RATE:.1f}s audio, "
                      f"{time.time() - t:.2f}s]")
            if mic.overflows:
                print(f"  (warning: {mic.overflows} audio overflows so far)")
    except KeyboardInterrupt:
        print("\nStopped by user")
    finally:
        mic.close()


if __name__ == "__main__":
    main()
