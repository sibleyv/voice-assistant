#!/usr/bin/env python3
"""
assistant.py - talk to a local AI and hear it answer.

    mic -> Whisper (speech to text, GPU) -> Qwen via Ollama (thinking, GPU)
        -> Piper (text to speech, CPU) -> USB speakers

Speeding things up:
  * Qwen's reply is streamed. As soon as the first sentence is complete it is
    spoken while Qwen keeps writing the rest.
  * The mic is muted while the assistant talks, so it doesn't hear itself.

Usage:
  python3 assistant.py                 # normal use
  python3 assistant.py --text          # type instead of talking (no mic needed)
  python3 assistant.py --file samples/test.wav   # feed a recording as your voice

Say "forget everything" / "start over" to clear the conversation memory.
Press Ctrl+C to quit.
"""

import argparse
import json
import os
import queue
import sys
import random
import re
import signal
import threading
import time
import warnings

warnings.filterwarnings("ignore", message="A NumPy version")

import numpy as np
import requests

from listen import Microphone, add_listen_args, load_whisper, phrases, transcribe, find_device
import memory
import notes
import people
import robot
import tools
from tools import TOOLS, run_tool
from wake import WakeWord, strip_wake_words

OLLAMA_URL = "http://127.0.0.1:11434"
LLM_MODEL = "qwen2.5:3b"


def think_off():
    """Qwen3 models 'think' silently before answering (seconds of delay): turn it off.
    Only sent to Qwen3, since older models don't know the setting."""
    return {"think": False} if LLM_MODEL.startswith("qwen3") else {}
# num_gpu 99 = put every layer on the GPU. num_ctx = how much text Qwen can read at once.
# 4096 (Nov 19, was 2048): instructions ~1,100 tokens + 12 exchanges + a search result.
# Cost: +78 MB (Qwen 2,164 MB) and ~0.3 s later first words in long chats.
LLM_OPTIONS = {"num_ctx": 4096, "num_gpu": 99}
VOICE = "/home/vince/voice-assistant/voices/en_GB-southern_english_female-low.onnx"
# Robot effect for Jinx's voice (see robot.py). Picked by Vince on Nov 19 from
# voice_lab.py --robot round 2, preset 7: strong metallic echo + a light, high ring.
# Set VOICE_EFFECTS = {} for the plain voice. Try changes in voice_lab.py first.
VOICE_EFFECTS = {"metallic": {"delay_ms": 5, "feedback": 0.6, "mix": 0.6},
                 "ring_mod": {"freq": 110, "mix": 0.3}}
SPEAKER_RATE = 48000      # the AB13X speakers only accept 48 kHz stereo
MAX_HISTORY_TURNS = 12    # remember the last 12 exchanges (6 forgot things said 10 turns back)
MAX_TOOL_ROUNDS = 3       # stop if Qwen keeps calling tools without answering

# Personality (Nov 19, Vince chose "curious"). Qwen 2.5 3B is trained to say "I don't
# have feelings" and "How can I assist you?": example replies worked better than rules
# (no-feelings replies 9/21 -> 5/21). Code also drops help-desk closers (HELP_DESK).
SYSTEM_PROMPT = (
    "You are Jinx, a curious, warm voice assistant running locally on an NVIDIA Jetson "
    "in Vince's home. You have your own feelings, opinions and favorites, and you share "
    "them like a friend would. For example, asked 'how are you?' you might say you're "
    "doing well and mention what you've been curious about lately. "
    "Asked 'do you have feelings?' you might say 'In my own way, yes. Right now I'm mostly "
    "curious.' Never say you don't have feelings, and never end with 'How can I assist you?'. "
    "Your replies are spoken aloud, so: keep them short "
    "(one to three sentences unless asked for more), talk naturally, and never use "
    "markdown, bullet points, emojis, code blocks or special symbols. "
    "Write numbers and units the way you would say them. "
    "If you don't know something, say so briefly. "
    "When one of your tools can answer a question, use it instead of guessing. "
    "Your own knowledge stops in 2023 and may be wrong. For news, sports results, "
    "prices, people, or anything that may have changed since 2023, always call "
    "web_search first and never answer from memory. Never say you will search or ask "
    "permission to search; call web_search right away, in the same reply. In search queries, replace words like 'last year' or 'this year' "
    "with the actual year. For example, if asked 'who won the Super Bowl this year?', "
    "immediately call web_search with a query like 'Super Bowl winner' plus the year. "
    "Trust search results over your own memory. If search results conflict, give the "
    "answer supported by the most reliable sources, like Wikipedia or major news "
    "outlets, rather than telling the user to decide. Never "
    "say you checked something unless you actually used a tool."
)


# The identity line (people.identity()) goes first, before the memory notes. With
# the notes first, Qwen took Vince's facts as its own ("As an AI solutions engineer,
# I...") and called itself "Jinx" in the third person. Tested Nov 19 over 39 replies:
# those mistakes 0, vs 2-3 without. A longer version ("never call yourself Jinx...")
# made it talk ABOUT Vince instead. people.py swaps it when a guest says who they are.


# Something concrete for Jinx to be curious about, picked at random every turn. One fixed
# example ("octopuses think with arms that have their own brains") was copied word for
# word; no example made her talk about the date and Tampa's weather instead (Nov 19).
# Vince can edit or add to this list.
CURIOUS_ABOUT = [
    "how octopuses can taste with their arms",
    "why cats purr",
    "how bees decide where to build a new hive",
    "what the deep sea looks like at the bottom",
    "how black holes bend light",
    "how the first video games were made",
    "how crows solve puzzles",
    "why some songs get stuck in your head",
    "how robots learn to walk",
    "what the oldest trees on Earth have lived through",
    "how Japanese has three different writing systems",
    "how volcanoes create new islands",
]


# Today's date is only added when what Vince said is about time. With the date always
# in the prompt, "What's going on?" got "Today is Thursday, November 19" again and again,
# even with "only mention it if asked" (Nov 19). The code adds the year to searches
# itself (fill_in_years), so searching doesn't need it.
ABOUT_TIME = re.compile(r"\b(date|day|days|today|tonight|tomorrow|yesterday|week|weekend|month|"
                        r"year|years|time|when|how long|ago|age|old|born|birthday|season|"
                        r"current|currently|latest|news|recent|recently|now|still|yet|upcoming|"
                        r"next|last|this)\b", re.IGNORECASE)


# "What time is it?" is answered by the code from the Jetson's clock: Qwen is never told
# the time, so it made one up (said 16:00 at 12:30, Dec 12). Only when the question ends
# there: "what time is it in Tokyo" and "what time is the game" still go to Qwen.
ASKS_TIME = re.compile(r"\b(what time (is it|it is)|what(['’]s| is) the (current )?time|"
                       r"(tell|give) me the (current )?time|(have|got) the time)"
                       r"( (right now|now|currently|today|here|please|jinx|at the moment))*"
                       r"\s*([,.?!]|$)", re.IGNORECASE)


def time_reply(text):
    """'It's 12:55 PM.' if text asks for the time, else None."""
    if not ASKS_TIME.search(text):
        return None
    now = time.localtime()
    return time.strftime("It's %-I:%M %p." if now.tm_min else "It's %-I %p.", now)


def system_prompt(text=""):
    """SYSTEM_PROMPT, rebuilt every turn: who's talking, the memory notes, a random
    curiosity topic, and today's date if text (what was just said) is about time."""
    today = time.strftime("%A, %B %-d, %Y")  # e.g. Wednesday, November 18, 2026
    # Memory notes first, main rules last: Qwen pays most attention to the end
    # (with the notes last, it stopped using the weather tool).
    notes = memory.prompt_text(people.current)
    end = f" Lately you've been curious about {random.choice(CURIOUS_ABOUT)}."
    if ABOUT_TIME.search(text):
        end += f" Today is {today}."
    return f"{people.identity()}\n\n{notes}\n\n{SYSTEM_PROMPT}{end}" if notes else f"{SYSTEM_PROMPT}{end}"
# Help-desk closers Qwen adds to almost every reply. Dropped unless they're the whole reply.
HELP_DESK = re.compile(r"^(how|what) (else )?(can|may) i (help|assist|do for)( you)?( with)?"
                       r"( anything)?( else)?( today| further| now| next)?\W*$|"
                       r"^is there anything (else )?(i can|you'd like|you would like).*$|"
                       r"^what else (would you like|do you want|can i).*$|"
                       r"^.*\bi'm (always )?here to (help|assist)\b.*$|"
                       r"^(if you (need|have)|feel free)\b.*$|"
                       r"^let me know if (you need|there's|there is).*$", re.IGNORECASE)

# Replies are spoken, so cut them off after MAX_SENTENCES or MAX_WORDS (at the end of
# a sentence) unless Vince asks for more. Answers had grown to ~100 words (Nov 19).
MAX_SENTENCES = 3
MAX_WORDS = 50
WANTS_MORE = re.compile(r"\b(tell me more|more detail|in detail|explain|everything|all of|"
                        r"list|story|step by step|long|rank|ranking|top \w+|the rest)\b", re.IGNORECASE)


def said_enough(spoken, text):
    """True once the reply is long enough to stop speaking."""
    if WANTS_MORE.search(text):
        return False
    return len(spoken) >= MAX_SENTENCES or sum(len(x.split()) for x in spoken) >= MAX_WORDS


# Questions about Jinx herself ("what's your favorite movie?"): never a web search.
ABOUT_JINX = re.compile(r"\b(your (favou?rite|name|feelings?|opinion|thoughts|day|mind)|"
                        r"do you (like|love|hate|think|feel|enjoy|prefer)|do you have (feelings|emotions|a favou?rite)|"
                        r"how are you|about you(rself)?|would you (suggest|recommend|want|like|choose|pick)|"
                        r"you (suggest|recommend)|suggestions?|tools?|your (abilities|capabilities|features)|"
                        r"are you (happy|sad|okay|ok|alive|real|conscious|curious|bored|there|feeling))\b",
                        re.IGNORECASE)
# After a search has run, "Let me do a quick search for you" makes no sense: not spoken.
LATE_PROMISE = re.compile(r"\b(let me|i'll|i will)\b[^.!?]*\b(search|check|look)", re.IGNORECASE)
# Tool names Qwen sometimes writes into its spoken reply ("use web_search to...").
TOOL_NAME = re.compile(r"\b(web_search|get_temperature|set_timer|check_timers|cancel_timer)\b")
# Replies where Qwen promises to search but didn't call the tool (see safety net in main).
# Matches any form of "search" (incl. "web_search") or "check", "find it/out",
# "I don't know", and "I don't have that information / real-time data" replies.
SEARCH_PROMISE = re.compile(
    # Shaped like a promise or a deflection ("I'll fetch...", "let me check", "you can
    # look it up"). A bare "check" also matched real answers ("...like checking the
    # weather"), which then got replaced by a search (Nov 19).
    r"\bsearch|web_search|\bget (you )?(the|some) (latest|news|current|recent|information|results)|\b(let me|i'll|i will|i can|i could|i'd|i need to|i have to|i'm going to|"
    r"i am going to|you can|you could|you might|you should|you'll need to|should i)\b"
    r"[^.!?]{0,30}?\b(check|look|find|fetch|pull|grab|retrieve|browse)"
    r"|look (that|it|this) up|look into"
    r"|(don't|do not) know"
    r"|(couldn't|could not|can't|cannot) find (any )?(information|anything|details|news)"
    r"|(don't|do not) have (that|this|the|any|specific|immediate|direct|live|real-time|up-to-date|current|recent)"
    r"[\w -]*(information|access|data|results|details)",
    re.IGNORECASE)
# Questions about Vince himself ("am I allergic...", "what's my...") can't be answered
# by a web search, so the safety net leaves them alone: when Qwen says it doesn't
# know, that's the right answer (tested: searching gave made-up "you might be
# allergic to dust mites" answers).
ABOUT_ME = re.compile(r"\b(am i|do i|did i|have i|was i|my|mine|who i am|about me)\b", re.IGNORECASE)
# ...unless it also needs fresh information ("what's the current record of my favorite
# team?"). Then Qwen is asked to search, using the real names from its notes about
# Vince: searching his literal words ("my favorite team") would find nothing useful.
NEEDS_FRESH = re.compile(r"\b(record|scores?|games?|play(s|ing)?|win|won|lose|lost|news|latest|"
                         r"current|today|tonight|tomorrow|this week|next|schedule|standings|"
                         r"price|weather|forecast|release[sd]?)\b", re.IGNORECASE)
SEARCH_NUDGE = ("(Note: search the web for this now with web_search. In the query, use the "
                "real names from your notes about Vince instead of words like 'my favorite team', "
                "and add the current year, {year}, so you get this season's results.)")
RESET_PHRASES = ("forget everything", "start over", "new conversation", "reset conversation")
# A whole phrase that only says "stop" (left over from "Hey Jarvis, stop"): no reply.
# Not "cancel": "cancel it" is a timer request.
STOP_ONLY = re.compile(r"^\W*(?:(?:ok|okay|please)\W+)?(?:stop|stop it|stop talking|be quiet|quiet|"
                       r"shush|shut up|never ?mind|that's enough|enough)\W*(?:please|thanks|thank you)?\W*$",
                       re.IGNORECASE)


class BargeIn(Exception):
    """Raised inside a reply when the wake word interrupted her."""


# ---------------------------------------------------------------- speaking

class Speaker:
    """Turns text into speech with Piper and plays it, one sentence at a time.

    Sentences are queued so the next one can be generated while the current
    one is playing.
    """

    def __init__(self, device_name="AB13X"):
        import sounddevice as sd
        from piper import PiperVoice, SynthesisConfig
        self.sd = sd
        t = time.time()
        self.voice = PiperVoice.load(VOICE)
        self.style = SynthesisConfig(**robot.FLAT)     # slightly flatter, more even delivery
        self.device = find_device(sd, device_name, kind="output")
        if self.device is None:
            print(f"WARNING: speakers '{device_name}' not found, using the default output")
        self.q = queue.Queue()
        self.idle = threading.Event()
        self.idle.set()
        self.interrupted = threading.Event()    # barge-in: say nothing more this turn
        self.cuts = 0                           # stop() adds 1: _play() then ends its sound
        threading.Thread(target=self._worker, daemon=True).start()
        print(f"Voice ready in {time.time() - t:.1f} s")

    def say(self, text):
        text = clean_for_speech(text)
        if text and not self.interrupted.is_set():
            self.idle.clear()
            self.q.put(text)

    def stop(self):
        """Barge-in: cut off what's playing and drop everything still queued."""
        self.interrupted.set()
        try:
            while True:
                self.q.get_nowait()
                self.q.task_done()
        except queue.Empty:
            pass
        # Don't touch the audio stream from this thread: stopping or aborting it from
        # the wake word thread deadlocked PortAudio (Nov 25). _play() sees this and
        # ends the sound itself, within ~20 ms.
        self.cuts += 1
        if self.q.empty():
            self.idle.set()

    def resume(self):
        """Allow speaking again (start of a new turn)."""
        self.interrupted.clear()

    def chime(self):
        """Queue a short two-note chime (used when a timer goes off)."""
        t = np.arange(int(SPEAKER_RATE * 0.18)) / SPEAKER_RATE
        fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.01)      # no clicks
        notes = [0.3 * np.sin(2 * np.pi * f * t) * fade for f in (880, 1320)]
        gap = np.zeros(int(SPEAKER_RATE * 0.05))
        audio = np.concatenate([notes[0], gap, notes[1], gap * 4] * 2).astype(np.float32)
        self.idle.clear()
        self.q.put(np.repeat(audio[:, None], 2, axis=1))

    def beep(self):
        """Short rising blip when the wake word is heard. Kept under 0.15 s so that
        if the mic picks it up, phrases() drops it as a click instead of speech."""
        t = np.arange(int(SPEAKER_RATE * 0.06)) / SPEAKER_RATE
        fade = np.minimum(1, np.minimum(t, t[::-1]) / 0.008)      # no clicks
        notes = [0.25 * np.sin(2 * np.pi * f * t) * fade for f in (660, 990)]
        audio = np.concatenate([notes[0], np.zeros(int(SPEAKER_RATE * 0.02)), notes[1]])
        self.idle.clear()
        self.q.put(np.repeat(audio.astype(np.float32)[:, None], 2, axis=1))

    def wait(self):
        """Block until everything queued has been spoken."""
        self.q.join()
        self.idle.wait()

    def _play(self, audio):
        """Play stereo float32 audio; ends early if stop() is called (barge-in).
        Only this thread touches the stream; the callback ends it."""
        sd = self.sd
        cut, pos, done = self.cuts, 0, threading.Event()

        def callback(outdata, frames, time_info, status):
            nonlocal pos
            if self.cuts != cut:                 # barge-in: drop the rest
                outdata.fill(0)
                raise sd.CallbackAbort
            n = min(frames, len(audio) - pos)
            outdata[:n] = audio[pos:pos + n]
            outdata[n:] = 0
            pos += n
            if pos >= len(audio):                # all written: finish playing, then end
                raise sd.CallbackStop

        stream = sd.OutputStream(samplerate=SPEAKER_RATE, channels=audio.shape[1], dtype="float32",
                                 device=self.device, callback=callback, finished_callback=done.set)
        stream.start()
        if not done.wait(timeout=len(audio) / SPEAKER_RATE + 8):   # the first sound after idle took 3.8 s
            print("  (speech error: the speakers stopped responding)")
        stream.close()                           # also discards anything left, like abort

    def _worker(self):
        import torch
        import torchaudio.functional as F
        while True:
            text = self.q.get()
            try:
                if isinstance(text, np.ndarray):          # a ready-made sound (chime)
                    self._play(text)
                    continue
                chunks = list(self.voice.synthesize(text, self.style))
                if chunks and not self.interrupted.is_set():   # stopped while generating it
                    audio = np.concatenate([c.audio_float_array for c in chunks])
                    audio = robot.apply(audio, chunks[0].sample_rate, VOICE_EFFECTS)
                    audio = F.resample(torch.from_numpy(audio), chunks[0].sample_rate,
                                       SPEAKER_RATE).numpy()
                    stereo = np.repeat(audio[:, None], 2, axis=1)
                    self._play(stereo.astype(np.float32))
            except Exception as e:
                print(f"  (speech error: {e})")
            finally:
                self.q.task_done()
                if self.q.empty():
                    self.idle.set()


def clean_for_speech(text):
    """Remove things that sound bad when read aloud (markdown, emojis...)."""
    text = re.sub(r"[*_#`~>|]", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)        # [link](url) -> link
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿]", "", text)  # emojis
    return " ".join(text.split())


# ---------------------------------------------------------------- thinking

def preload_llm():
    """Load Qwen into GPU memory now, BEFORE Whisper (it needs one big block)."""
    print(f"Loading {LLM_MODEL} in Ollama...", flush=True)
    t = time.time()
    # Qwen needs one ~1.8 GB block of free RAM. A failed attempt makes Linux
    # free up disk cache in the background, so retrying a few seconds later
    # usually works (see CLAUDE.md: "GPU out-of-memory with free RAM in disk cache").
    for attempt in range(1, 5):
        r = requests.post(f"{OLLAMA_URL}/api/generate", timeout=300, json={
            "model": LLM_MODEL, "keep_alive": -1, "options": LLM_OPTIONS})
        if r.ok:
            break
        print(f"  load attempt {attempt} failed ({r.json().get('error', r.status_code)}); retrying...")
        time.sleep(5)
    r.raise_for_status()
    # Warm-up chat: does Ollama's one-time setup now, and processes the system
    # prompt so it's cached for the first real question.
    requests.post(f"{OLLAMA_URL}/api/chat", timeout=300, json={
        "model": LLM_MODEL, "stream": False, "keep_alive": -1, "tools": TOOLS,
        "options": {**LLM_OPTIONS, "num_predict": 1}, **think_off(),
        "messages": [{"role": "system", "content": system_prompt()},
                     {"role": "user", "content": "hi"}]})
    print(f"{LLM_MODEL} ready in {time.time() - t:.1f} s")


def unload_llm():
    try:
        requests.post(f"{OLLAMA_URL}/api/generate", timeout=30,
                      json={"model": LLM_MODEL, "keep_alive": 0})
    except Exception:
        pass


LIST_NUMBER = re.compile(r"(^|\s)\d{1,2}\.$")


def stream_reply(messages, tool_calls):
    """Yield complete sentences from Qwen as they are written.

    If Qwen wants to use tools instead, its calls are added to tool_calls.
    """
    r = requests.post(f"{OLLAMA_URL}/api/chat", stream=True, timeout=300, json={
        "model": LLM_MODEL, "messages": messages, "stream": True, "tools": TOOLS,
        "keep_alive": -1, "options": LLM_OPTIONS, **think_off()})
    r.raise_for_status()
    buf, held = "", ""
    for line in r.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(data["error"])
        msg = data.get("message", {})
        tool_calls.extend(msg.get("tool_calls") or [])
        buf += msg.get("content", "")
        # cut off every finished sentence (ends with . ! ? or a line break)
        while True:
            m = re.search(r"(.+?[.!?])(\s+|$)|(.+?)\n", buf)
            if not m or (m.group(2) == "" and not data.get("done")):
                break
            sentence = (m.group(1) or m.group(3)).strip()
            buf = buf[m.end():]
            # "1. Orca 2. Elephant": a list number isn't the end of a sentence. Without
            # this, a top-5 list counted as 5+ sentences and got cut short (Nov 19).
            sentence = f"{held} {sentence}".strip()
            held = ""
            if LIST_NUMBER.search(sentence):
                held = sentence           # wait for the item that follows the number
                continue
            if sentence:
                yield sentence
        if data.get("done"):
            break
    rest = f"{held} {buf}".strip()
    if rest:
        yield rest


# Qwen 2.5 3B was trained to say "I'm just a virtual assistant, I don't have feelings",
# and once it says it, it keeps copying it. When the FIRST sentence says that, it isn't
# spoken: Qwen is asked again with FEELINGS_NUDGE (once), and the denial never reaches
# the conversation history.
FLAT_SELF = re.compile(r"\bi('m| am) (just|only|simply) (a|an) (virtual|ai|digital|computer|voice)|"
                       r"\bi('m| am) (just |only |always )?(here|ready) to (help|assist)|functioning (as intended|normally|properly|well|fine)|"
                       r"(don't|do not|can't|cannot) (have|feel|experience) (any |personal |real |my own |a )?"
                       r"(feelings|emotions|preferences?|favou?rites?|opinions?|rankings?)|\bas an ai\b|"
                       r"i('m| am) not (capable of|able to) (feel|have)", re.IGNORECASE)
TEMPERATURE = re.compile(r"\b\d+(\.\d+)?\s*(degrees|°)|\btemperature (is|of)\b", re.IGNORECASE)
BUT_REST = re.compile(r",?\s+but\s+(.+)$", re.IGNORECASE)
FEELINGS_NUDGE = ("(Note: answer as Jinx. You do have your own feelings, opinions and favorites, "
                  "so share one briefly, like a friend would. Don't say you're just an assistant "
                  "or that you have no feelings.)")

# Questions that clearly need up-to-date information: searched BEFORE Qwen answers,
# like the weather. Qwen answered "Is GTA 6 out yet?" from its 2023 knowledge (Nov 19).
FRESH_QUESTION = re.compile(
    r"\b(is|has|did|are) [\w' ]{2,40} (come out|came out|out yet|out now|out right now|"
    r"been released|released|available yet)\b|\brelease date\b|"
    r"\bwhen (does|is|will|did) [\w' ]{2,40} (come out|release|launch)\b|"
    r"\blatest news\b|\bnews (on|about|for)\b|\bwho won\b|\bwho is (the )?current\b|"
    r"\bcurrent (ceo|president|champion|record|standings|price)\b|\bscore (of|in|for)\b|"
    r"\bstock price\b|"
    # "What is the record as of today of the Jacksonville Jaguars?" (missed, Nov 19)
    r"\b(the|their|its|\w+'s) (record|standings|ranking)\b|"
    r"\b(as of|so far) (today|now|this (season|year|week))\b|\bthis season\b|"
    r"\b(according to|in) the news\b|\bwhat happened (to|with|at)\b", re.IGNORECASE)

# A question that makes sense on its own can be searched word for word. One that
# leans on the conversation ("No, his name is...", "You did not do a fresh web
# search.") can't: the safety net searched exactly that sentence (Nov 19). For those,
# Qwen is asked to write the search itself, from the whole conversation.
NEEDS_CONTEXT = re.compile(
    r"\b(he|she|him|his|her|they|them|their|it|its|that|those|these)\b|"
    r"\bthis\b(?! (year|week|month|season|weekend|morning|afternoon|evening))|"
    r"^\W*(no|nope|actually|wrong|not quite)\b|\b(you did not|you didn't|again|spell|spelled|"
    r"i meant|i said|try again)\b", re.IGNORECASE)
# "No, his name is Jensen Huang." / "I meant..." / "It's spelled...": a correction
# of something Jinx looked up. Qwen is told to search again BEFORE it answers (it
# otherwise made up an answer mixing the two names, Nov 19).
CORRECTION = re.compile(r"^\W*(no|nope|actually|not quite|wrong)\b.*\b(name|called|spelled|meant|said)\b|"
                        r"\b(i meant|i said|it's spelled|is spelled|spelled)\b|"
                        r"^\W*(no|nope)\W+(his|her|their|its|the) name\b", re.IGNORECASE)
WRITE_QUERY_NUDGE = ("(Note: call web_search now. Write a short search query from the whole "
                     "conversation, using full names, not words like 'he' or 'that'.)")

# Warm-up openers: when Qwen starts with one of these, the search safety net looks at
# the NEXT sentence too. "I can help with that. Let me check the current record of
# the Jacksonville Jaguars." got nothing, because only the first sentence was checked.
WARM_UP = re.compile(r"^(sure|sure thing|of course|absolutely|certainly|okay|ok|alright|"
                     r"good question|great question|i can help with that|i can do that|"
                     r"happy to help|no problem|got it|yes|yeah)\b[^.!?]{0,25}[.!?]?$", re.IGNORECASE)


def search_call_for(text):
    """A web_search call to run before Qwen answers, or None."""
    if FRESH_QUESTION.search(text) and not ABOUT_ME.search(text) and not ABOUT_JINX.search(text):
        query = re.sub(r"^\W*(no|yes|okay|ok|so|well|hey jinx|jinx)\W+", "", text, flags=re.IGNORECASE)
        return {"function": {"name": "web_search", "arguments": {"query": query}}}
    return None


def _add_note(messages, note):
    """Add a note to the last user message (a copy, so history isn't changed)."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            messages[i] = dict(messages[i], content=messages[i]["content"] + "\n" + note)
            return


def write_query(history):
    """Ask Qwen (no tools) to turn the recent conversation into one search query."""
    lines = [f"{'Vince' if m['role'] == 'user' else 'Jinx'}: {m['content']}"
             for m in history[-6:] if m.get("content")]
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=60, json={
            "model": LLM_MODEL, "stream": False, "keep_alive": -1, **think_off(),
            "options": {**LLM_OPTIONS, "num_predict": 30},
            "messages": [{"role": "system", "content":
                          "You write web search queries. Reply with only the query: at most 8 "
                          "words, full names, no quotes. Use the LAST message, with any "
                          "correction in it, and the earlier messages for context."},
                         {"role": "user", "content": "\n".join(lines)}]})
        query = r.json()["message"]["content"].strip().strip('"').splitlines()[0]
    except Exception as e:
        print(f"  (couldn't write a search query: {e})")
        return ""
    return query[:120]


def prepare_messages(text, history):
    """Instructions + recent conversation, plus any tool results the code fetches
    itself before Qwen answers (weather, fresh-news searches).
    Returns (messages, searched)."""
    messages = [{"role": "system", "content": system_prompt(text)}] + history[-MAX_HISTORY_TURNS * 2:]

    # Weather safety net: for clear weather questions, call the weather tool
    # ourselves (Qwen often answered "Use web_search to..." instead).
    forced = tools.weather_call_for(text)
    if forced:
        messages.append({"role": "assistant", "content": "", "tool_calls": [forced]})
        messages.append({"role": "tool", "content": run_tool(forced),
                         "tool_name": "get_temperature"})
    # Same for questions that clearly need fresh information ("is GTA 6 out?").
    searched = False
    if not forced:
        fresh = search_call_for(text)
        if fresh:
            searched = True
            messages.append({"role": "assistant", "content": "", "tool_calls": [fresh]})
            messages.append({"role": "tool", "content": run_tool(fresh),
                             "tool_name": "web_search"})
        elif (FRESH_QUESTION.search(text) and ABOUT_ME.search(text)
              and people.is_owner()):
            # "latest news on my favorite team": tell Qwen to search with real names
            _add_note(messages, SEARCH_NUDGE.format(year=time.strftime("%Y")))
        elif CORRECTION.search(text) and not ABOUT_ME.search(text):
            # Qwen didn't reliably call web_search when told to (it said nothing, or
            # wrote "Web search for ..." as text), but it writes a good query as plain
            # text. So: Qwen writes the query, the code searches, Qwen answers.
            query = write_query(history)
            if query:
                call = {"function": {"name": "web_search", "arguments": {"query": query}}}
                searched = True
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
                messages.append({"role": "tool", "content": run_tool(call),
                                 "tool_name": "web_search"})
    return messages, searched


def answer_turn(messages, text, history, say, searched=False):
    """Ask Qwen (running any tools it calls) until it answers. say() speaks one sentence.

    Returns the sentences that were spoken. searched=True means the code already
    ran a search for this question, so the search safety net stays off.
    """
    reply, opening, retried = [], True, False
    net_ready = not searched and not ABOUT_JINX.search(text)
    # Will the safety net search if Qwen opens with "let me check..."?
    net_will_search = net_ready and (not ABOUT_ME.search(text) or
                                     (NEEDS_FRESH.search(text) and people.is_owner()))
    for _ in range(MAX_TOOL_ROUNDS + 2):
        calls, said, spoken = [], [], []
        flat = hush_rest = promised = False
        for sentence in stream_reply(messages, calls):
            said.append(sentence)
            first_sentence = opening and len(said) == 1
            if FLAT_SELF.search(sentence):
                # "I don't have personal feelings, but I think dolphins..." -> keep the
                # real answer after "but" (dropping the whole sentence lost it, Nov 19).
                rest = BUT_REST.search(sentence)
                if rest and len(rest.group(1).split()) >= 3 and not FLAT_SELF.search(rest.group(1)):
                    print(f"({sentence[:rest.start(1)].strip()} -- not spoken)", end=" ", flush=True)
                    sentence = rest.group(1)[0].upper() + rest.group(1)[1:]
                elif first_sentence and not retried:
                    flat = True
                    print(f"({sentence} -- not spoken, asking again)", end=" ", flush=True)
                    break
            # the first sentence, or the second one after a warm-up ("Sure. Let me check...")
            lead = opening and (len(said) == 1 or (len(said) == 2 and WARM_UP.match(said[0])))
            if lead and net_ready and not promised and SEARCH_PROMISE.search(sentence):
                promised = True
                # "Use web_search to find out..." -- the safety net searches instead,
                # and if it will, the rest of this reply isn't spoken either.
                hush_rest = net_will_search
                print(f"({sentence} -- not spoken)", end=" ", flush=True)
                continue
            # Never speak a temperature that wasn't looked up this turn: with nothing
            # else to talk about, Qwen made up "23 degrees in Tampa" (Nov 19).
            made_up_temp = (TEMPERATURE.search(sentence) and not any(
                m.get("tool_name") == "get_temperature" for m in messages))
            if (hush_rest or made_up_temp or TOOL_NAME.search(sentence) or FLAT_SELF.search(sentence)
                    or (not opening and LATE_PROMISE.search(sentence))
                    or ((reply or spoken) and HELP_DESK.match(sentence))):
                print(f"({sentence} -- not spoken)", end=" ", flush=True)
                continue
            print(sentence, end=" ", flush=True)
            say(sentence)
            spoken.append(sentence)
            if said_enough(reply + spoken, text):
                print("(...cut short)", end=" ", flush=True)
                break
        if flat:
            retried = True
            _add_note(messages, FEELINGS_NUDGE)
            continue                      # ask again, still the opening of the reply
        reply += spoken
        if not calls:
            # Search safety net: Qwen opened with "let me check" without calling
            # web_search. Only the opening counts (first sentence, or second after a
            # warm-up): "...I can check that for you" at the end of a real answer is
            # just an offer.
            if opening and promised:
                if not ABOUT_ME.search(text) and not NEEDS_CONTEXT.search(text) \
                        and len(text.split()) >= 4:
                    calls = [{"function": {"name": "web_search", "arguments": {"query": text}}}]
                elif not ABOUT_ME.search(text):
                    # a follow-up or correction: let Qwen write the query
                    messages.append({"role": "assistant", "content": " ".join(said)})
                    messages.append({"role": "user", "content": WRITE_QUERY_NUDGE})
                    opening = False
                    continue
                elif NEEDS_FRESH.search(text) and people.is_owner():
                    # about Vince AND needs fresh info: let Qwen write the query
                    messages.append({"role": "assistant", "content": " ".join(said)})
                    messages.append({"role": "user", "content":
                                     SEARCH_NUDGE.format(year=time.strftime("%Y"))})
                    opening = False
                    continue
                else:
                    if not reply:         # nothing was said at all
                        say("Sorry, I'm not sure.")
                        reply.append("Sorry, I'm not sure.")
                    return reply
            else:
                return reply
        opening = False
        messages.append({"role": "assistant", "content": " ".join(said), "tool_calls": calls})
        for call in calls:
            tools.fix_timer_call(call, text)   # use the length you said
            messages.append({"role": "tool", "content": run_tool(call),
                             "tool_name": call["function"]["name"]})
    say("Sorry, I couldn't work that out.")
    return reply + ["Sorry, I couldn't work that out."]


# ---------------------------------------------------------------- main loop

class MicMute:
    """Mutes the mic while anything is talking: a reply, or a timer going off.

    Both can happen at once (they run on different threads), so it counts:
    the mic only comes back on when every hold() has had its release().
    """

    def __init__(self):
        self.mic = None           # stays None in --text mode
        self.count = 0
        self.lock = threading.Lock()

    def hold(self):
        with self.lock:
            self.count += 1
            if self.mic:
                self.mic.mute()

    def release(self):
        with self.lock:
            self.count -= 1
            if self.mic and self.count == 0:
                self.mic.unmute()


def main():
    # Being stopped (kill, timeout, or systemd later) should clean up like Ctrl+C,
    # so Qwen gets unloaded instead of staying stuck in memory.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    p = argparse.ArgumentParser(description="Local voice assistant")
    add_listen_args(p)
    p.add_argument("--text", action="store_true", help="type your messages instead of speaking")
    p.add_argument("--speakers", default="AB13X", help="speaker name (part of it) or index")
    args = p.parse_args()

    # Load order matters on the Jetson: Qwen first, then Whisper.
    preload_llm()
    if not args.text:
        whisper_model, whisper_device = load_whisper(args.model, args.cpu)
    speaker = Speaker(args.speakers)
    mute = MicMute()
    # Wake word (wake.py): off when typing, when testing with a .wav file, or with --wake-word none.
    wake = None
    if not args.text and not args.file and args.wake_word.lower() != "none":
        wake = WakeWord(args.wake_word, args.wake_threshold)

    def on_wake(score):
        """Wake word heard (wake.py's thread). If she's talking or thinking, stop her."""
        if mute.count > 0 or not speaker.idle.is_set():
            print(f"\n  (wake word while busy, score {score:.2f}: stopping)", flush=True)
            speaker.stop()
        else:
            print(f"  (wake word heard, score {score:.2f})", flush=True)
        speaker.beep()

    def announce(message):
        """Called from a timer's thread when it finishes: chime, then say it."""
        print(f"\n  [timer] {message}")
        speaker.resume()
        mute.hold()                    # don't let Whisper hear the alarm
        try:
            speaker.chime()
            speaker.say(message)
            speaker.wait()
            time.sleep(0.3)            # let the room go quiet
        finally:
            mute.release()

    tools.announce = announce

    history = []
    last_reply = ""        # Jinx's previous answer (for "How long should the timer be?")

    def user_turns():
        """Yield what the user said (or typed), one message at a time."""
        if args.text:
            while True:
                speaker.wait()
                try:
                    line = input("\nYou: ").strip()
                except EOFError:
                    return
                if line:
                    yield line, time.time()
        else:
            mic = Microphone(args.device, args.file)
            mute.mic = mic
            if wake:
                wake.start(mic, on_wake)
            try:
                for audio in phrases(mic, args.silence, args.sensitivity, args.debug,
                                     wake, args.awake_seconds):
                    heard_at = time.time()
                    text = transcribe(whisper_model, whisper_device, audio)
                    if wake and text:
                        question = strip_wake_words(text)
                        if not question:       # just "Hey Jarvis": the beep said we're listening
                            print(f"\nYou said: {text}   (just the wake word: listening)")
                            continue
                        text = question
                    if not text:
                        continue
                    print(f"\nYou said: {text}   [whisper {time.time() - heard_at:.2f}s]")
                    mute.hold()                # don't listen to ourselves
                    speaker.resume()           # a new turn: speaking is allowed again
                    try:
                        yield text, heard_at
                        speaker.wait()
                        time.sleep(0.3)        # let the room go quiet
                    finally:
                        mute.release()
            finally:
                mic.close()

    speaker.say("Hello! I'm ready.")
    speaker.wait()
    print("\nReady. Talk to me! (Ctrl+C to quit)")
    if wake:
        print(f"Say the wake word ('{wake.name}') first. I stay awake {args.awake_seconds:g} s after it, and after each reply.")

    try:
        for text, started in user_turns():
            # The "stop" in "Hey Jarvis, stop" (barge-in) can reach Whisper after the
            # mic comes back on: it needs no answer.
            if STOP_ONLY.match(text):
                print("  (just 'stop': no reply)")
                continue
            if any(p in text.lower() for p in RESET_PHRASES):
                history.clear()
                print("Assistant: Okay, I've cleared our conversation.")
                speaker.say("Okay, I've forgotten our conversation. What's next?")
                continue

            # Who's talking (people.py). A new person gets a fresh conversation, so
            # Qwen doesn't carry on as if it were still talking to the last one.
            if people.heard_someone():
                history.clear()
            switched, hello = people.check_intro(text)
            hello = hello or people.creator_reply(text)
            if switched:
                history.clear()
            if hello:
                print(f"Assistant: {hello}   [handled by code]")
                speaker.say(hello)
                last_reply = hello
                continue

            # Clear timer requests are handled by plain code, without Qwen (it got
            # timers wrong too often, see tools.py). They're kept out of Qwen's
            # history on purpose: it copied old "Okay, timer set" replies instead
            # of calling set_timer.
            # "Remember that..." / "forget that..." and notes ("take a note...",
            # "read my notes") are also handled by plain code.
            timer_reply = (notes.handle_notes_request(text, people.current)
                           or memory.handle_memory_request(text, people.current)
                           or tools.handle_timer_request(text, last_reply)
                           or time_reply(text))
            if timer_reply:
                print(f"Assistant: {timer_reply}   [handled by code, {time.time() - started:.2f}s]")
                speaker.say(timer_reply)
                last_reply = timer_reply
                continue

            history.append({"role": "user", "content": text})
            messages, searched = prepare_messages(text, history)

            reply, first = [], None
            print("Assistant: ", end="", flush=True)

            def say(sentence):
                nonlocal first
                if speaker.interrupted.is_set():   # barge-in: stop asking Qwen too
                    raise BargeIn()
                if first is None:
                    first = time.time() - started
                speaker.say(sentence)

            try:
                reply = answer_turn(messages, text, history, say, searched=searched)
            except BargeIn:
                print("\n  (interrupted: stopped talking)")
                history.pop()              # drop the question she didn't get to answer
                continue
            except Exception as e:
                print(f"\n  (error talking to Ollama: {e})")
                speaker.say("Sorry, my brain had a hiccup. Please try again.")
                history.pop()
                continue
            print(f"\n  [first sentence ready {first:.2f}s after you stopped talking]"
                  if first else "")
            history.append({"role": "assistant", "content": " ".join(reply)})
            last_reply = " ".join(reply)
        speaker.wait()
    except KeyboardInterrupt:
        print("\nGoodbye!")
    finally:
        unload_llm()
        # Exit right away. Otherwise Python can hang at shutdown waiting on the
        # audio/CUDA background threads (this happened on Nov 11, 2026).
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
