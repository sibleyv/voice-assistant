"""
wake.py - wake word detection on the CPU. Two engines:

- LiveKit (default since Nov 25): a .onnx file from `livekit-wakeword train`, run by
  the copied runtime in lkwake/ (Apache-2.0, numpy + onnxruntime only). Default model:
  wakewords/hey_jinx.onnx (our own, trained Dec 12). LiveKit's stock "Hey Jarvis" is
  still there: --wake-word wakewords/hey_jarvis_livekit.onnx
- openWakeWord: give a model NAME instead of a path (--wake-word hey_jarvis). Its
  stock models are non-commercial (CC BY-NC-SA). Tested Nov 25: 5/5 on Vince's voice.

Synthetic test Nov 25 (24 clips each): LiveKit caught "Hey Jarvis" over Jinx's own
voice far more often (24/24 vs 16/24), never fired on "Jarvis" inside a sentence
(0 vs 2/24), and uses ~3.5% of a core vs ~22%; on clean speech it caught fewer (18 vs 23).

WakeWord.start() scores every 30 ms mic block on its own thread, even while
the mic is muted for Jinx's speech, so "Hey Jarvis" can interrupt her (barge-in).
listen.phrases() reads WakeWord.last to decide which phrases are for her.
"""

import os
import queue
import re
import threading
import time
from math import gcd

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WAKE_WORD = "wakewords/hey_jinx.onnx"
WAKE_RATE = 16000     # both engines want 16 kHz audio...
CHUNK_SECONDS = 0.08  # ...in 80 ms chunks (1280 samples)
# The wake phrase as Whisper writes it, removed from the start of what was said
# so Qwen only gets the question. Jinx is included for a future "Hey Jinx" model
# (and because the Whisper hint can turn "Jarvis" into "Jinx").
WAKE_TEXT = re.compile(r"^\W*(?:(?:hey|hi|hay|okay|ok)\W+)?(?:jarvis|jervis|travis|jinx)\b\W*",
                       re.IGNORECASE)


def strip_wake_words(text):
    """'Hey Jarvis, what time is it?' -> 'what time is it?'   'Hey Jarvis.' -> ''"""
    rest = WAKE_TEXT.sub("", text, count=1)
    return rest[:1].upper() + rest[1:]


class WakeWord:
    def __init__(self, model=DEFAULT_WAKE_WORD, threshold=0.35):
        t = time.time()
        self.threshold = threshold
        self.last = 0.0             # time of the last detection
        self.pending = []           # openWakeWord: mic blocks not scored yet
        self.resampler = None       # LiveKit: made on the first block (needs the mic's rate)
        if model.endswith(".onnx"):
            import onnxruntime as ort
            from lkwake.model import WakeWordModel
            path = model if os.path.isabs(model) else os.path.join(HERE, model)
            # One thread, no spinning: onnxruntime's default thread pool spins between
            # steps and took 20% of a core instead of 3.8% (measured Nov 25), same speed.
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.livekit = True
            self.model = WakeWordModel(models=[path], sess_options=opts)   # expects 16 kHz
            self.name = os.path.basename(path)[:-5]
        else:
            from openwakeword.model import Model
            self.livekit = False
            self.model = Model(wakeword_models=[model], inference_framework="onnx")
            self.name = model
        engine = "LiveKit" if self.livekit else "openWakeWord"
        print(f"Wake word '{self.name}' ({engine}) ready in {time.time() - t:.1f} s")

    def start(self, mic, on_wake):
        """Listen on a thread of its own; call on_wake(score) at each detection."""
        mic.wake_q = queue.Queue()

        def run():
            while True:
                score = self.heard(mic.wake_q.get(), mic.rate)
                if score is not None:
                    on_wake(score)

        threading.Thread(target=run, daemon=True).start()

    def heard(self, block, rate):
        """Add a mic block. Returns the score when the wake word was just said, else None."""
        score = self._score_livekit(block, rate) if self.livekit else self._score_oww(block, rate)
        if score is None:
            return None
        now = time.time()
        if score >= self.threshold and now - self.last > 2:   # one detection per "Hey Jarvis"
            self.last = now
            self.model.reset()
            return score
        return None

    def _score_livekit(self, block, rate):
        """LiveKit takes blocks of any length and scores each finished 80 ms step."""
        if rate != WAKE_RATE:
            if self.resampler is None:
                from lkwake._resample import Resampler
                self.resampler = Resampler(rate)
            block = self.resampler(block)
        return max(self.model.predict(block).values())

    def _score_oww(self, block, rate):
        """openWakeWord wants exactly 80 ms of 16-bit audio per call."""
        self.pending.append(block)
        need = int(rate * CHUNK_SECONDS)
        if sum(len(b) for b in self.pending) < need:
            return None
        audio = np.concatenate(self.pending)
        chunk, rest = audio[:need], audio[need:]
        self.pending = [rest] if len(rest) else []
        if rate != WAKE_RATE:
            from scipy.signal import resample_poly
            g = gcd(WAKE_RATE, rate)
            chunk = resample_poly(chunk, WAKE_RATE // g, rate // g)
        pcm = (np.clip(chunk, -1, 1) * 32767).astype(np.int16)
        return max(self.model.predict(pcm).values())
