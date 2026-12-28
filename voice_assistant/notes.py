"""
notes.py - a shared notes list for Jinx, kept in notes.json.

    "Take a note: buy an HDMI cable"      -> saved (with who said it and when)
    "Take a note" ... "Buy an HDMI cable" -> Jinx asks what it should say first
    "Read my notes" / "Do I have any notes?"
    "Delete the HDMI note" / "Delete my last note"
    "Clear all my notes" -> asks "Are you sure?" first

Unlike memory.json, notes are NOT added to Jinx's instructions: they are only read
out when asked, so they cost no context and no RAM. Everyone (Vince and guests)
shares the one list; each note remembers who added it.

Like timers and memory, this is plain code (handle_notes_request), not Qwen.
notes.json can be edited by hand: a list of {"text", "by", "time"}.
"""

import datetime
import json
import os
import re
import shutil
import time

import memory

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES_FILE = os.path.join(HERE, "notes.json")
READ_AT_ONCE = 5          # "read my notes" reads the newest 5; "read all my notes" reads all
FOLLOW_UP_SECONDS = 30    # how long Jinx waits for the note after "take a note"

# ---------------------------------------------------------------- the file


def load_notes():
    if not os.path.exists(NOTES_FILE):
        return []
    with open(NOTES_FILE) as f:
        return json.load(f)


def _write(notes):
    if os.path.exists(NOTES_FILE):
        shutil.copy(NOTES_FILE, NOTES_FILE + ".bak")   # undo a mistaken delete by hand
    with open(NOTES_FILE, "w") as f:
        json.dump(notes, f, indent=2, ensure_ascii=False)
        f.write("\n")


def add_note(text, by):
    notes = load_notes()
    notes.append({"text": text, "by": by, "time": datetime.datetime.now().isoformat(timespec="minutes")})
    _write(notes)


# ---------------------------------------------------------------- speaking them


def when_said(iso):
    """'today', 'yesterday', 'on Monday', 'on November 3'."""
    try:
        day = datetime.datetime.fromisoformat(iso).date()
    except (TypeError, ValueError):
        return ""
    days = (datetime.date.today() - day).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    if days < 7:
        return "on " + day.strftime("%A")
    return "on " + day.strftime("%B %-d")


def _spoken(note, speaker):
    """The person who wrote it hears "you need to renew your passport" (saved as
    "I need to renew my passport"); anyone else hears "Vince added: I need to...". """
    text = note["text"].rstrip(".?! ")
    if note.get("by") == speaker:
        return f"{memory.to_second_person(text)}."
    return f"{note.get('by', 'someone')} added: {text}."


def read_notes(speaker, everything=False):
    """Newest first, grouped by day: "Today: buy coffee. Maya added: dog food. Yesterday: ..." """
    notes = load_notes()
    if not notes:
        return "You don't have any notes."
    newest = list(reversed(notes))
    shown = newest if everything else newest[:READ_AT_ONCE]
    parts, last_day = [], None
    for n in shown:
        day = when_said(n.get("time"))
        if day != last_day:
            parts.append(f"{day[0].upper()}{day[1:]}:" if day else "")
            last_day = day
        parts.append(_spoken(n, speaker))
    count = "one note" if len(notes) == 1 else f"{len(notes)} notes"
    more = len(notes) - len(shown)
    tail = f" And {more} older. Say 'read all my notes' to hear them." if more else ""
    return f"You have {count}. " + " ".join(p for p in parts if p) + tail


# ---------------------------------------------------------------- understanding requests

_START = r"^\W*(?:(?:hey |okay |ok )?jinx\W+)?(?:please |can you |could you |would you |i want you to |i need you to )?"
ADD = re.compile(
    _START + r"(?:(?:take|make|add|write|jot)(?: down)? (?:a |another )(?:quick )?note"
             r"|note to self|write (?:this |that )?down|jot (?:this |that )?down|note (?=that\b))"
             r"(?: that| to| saying| of| about)?\W*(?P<text>.*)$", re.IGNORECASE)
ADD_TO = re.compile(_START + r"(?:add|put|write) (?P<text>.+?) (?:to|in|on) (?:my|the) notes?\W*$", re.IGNORECASE)
# Reading is searched for ANYWHERE in the sentence: Vince said "Now can you read all
# of my notes?", "Do I have any notes present?", "read the note back to me" (Nov 19)
# and the first, strict version missed every one.
READ = re.compile(
    r"\b(?:read|tell me|list|give me|go (?:through|over)|repeat|say)\b[^.?!]{0,25}?\bnotes?\b"
    r"|\b(?:do|have|did) (?:i|we|you) (?:got |have |still )?(?:any|some) notes?\b|^\W*any notes\W*$"
    r"|\bwhat(?:'s| is| are| was)? (?:in |on )?(?:my|the) notes?\b|\bwhat notes\b|\bhow many notes\b"
    r"|\b(?:did|have) you (?:save|get|got|take|write|keep)[^.?!]{0,20}?\bnotes?\b"
    r"|^\W*(?:(?:my|the) )?notes?,? please\W*$|^\W*(?:my |the )?notes\W*$", re.IGNORECASE)
LAST_READ = re.compile(r"\b(?:last|latest|newest|most recent) note\b", re.IGNORECASE)
READ_ALL = re.compile(r"\ball\b|\bevery\b", re.IGNORECASE)
CLEAR = re.compile(
    _START + r"(?:clear|delete|erase|remove|wipe)(?: out)? (?:all )?(?:of )?(?:my |the )?(?:all )?notes\W*$",
    re.IGNORECASE)
DELETE = re.compile(
    _START + r"(?:delete|remove|erase|cross off|scratch|get rid of)(?: the)? (?P<what>.+?)\W*$", re.IGNORECASE)
LAST = re.compile(r"^(?:my |the )?(?:last|latest|newest|most recent) note$", re.IGNORECASE)
YES = re.compile(r"^\W*(yes|yeah|yep|sure|do it|go ahead|confirm|i'm sure|yes please)\b", re.IGNORECASE)
STOP_WORDS = set("the a an my note notes about that this to from of on in for and".split())

FILLER = re.compile(r"^\W*(?:(?:now|so|okay|ok|alright|all right|well|and|also|then|great|cool|hey jinx|jinx|"
                    r"let's try (?:that )?again|try again|one more time)\W+)+", re.IGNORECASE)

_waiting = {"for": None, "since": 0.0}   # "text" after "take a note", "clear" after "clear all notes"


def _words(text):
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP_WORDS}


def _delete(what):
    notes = load_notes()
    if not notes:
        return "You don't have any notes."
    if LAST.match(what):
        gone = notes.pop()
        _write(notes)
        return f"Okay, I deleted your last note: {gone['text'].rstrip('.')}."
    wanted = _words(re.sub(r"\bnotes?\b", "", what))
    if not wanted:
        return "Which note should I delete?"
    scored = sorted(((len(wanted & _words(n["text"])), i) for i, n in enumerate(notes)), reverse=True)
    best, i = scored[0]
    if best == 0:
        return "I couldn't find a note like that."
    if len(scored) > 1 and scored[1][0] == best:
        a, b = notes[i]["text"], notes[scored[1][1]]["text"]
        return f"Which one? {a.rstrip('.')}, or {b.rstrip('.')}?"
    gone = notes.pop(i)
    _write(notes)
    return f"Okay, I deleted the note: {gone['text'].rstrip('.')}."


def handle_notes_request(text, speaker):
    """If this is about notes, do it and return what to say. Otherwise None."""
    text = text.strip()
    waiting, _waiting["for"] = _waiting["for"], None
    if waiting and time.time() - _waiting["since"] < FOLLOW_UP_SECONDS:
        if waiting == "text":
            note = text.strip(" .,:?!")
            if len(note.split()) >= 1 and not re.match(r"^\W*(never ?mind|cancel|forget it|nothing)\W*$", note, re.I):
                add_note(note, speaker)
                return "Noted."
            return "Okay, no note."
        if waiting == "clear":
            if YES.match(text):
                n = len(load_notes())
                _write([])
                return f"Okay, I deleted all {n} notes." if n != 1 else "Okay, I deleted your note."
            return "Okay, I'll keep them."

    if CLEAR.match(FILLER.sub("", text)):
        n = len(load_notes())
        if not n:
            return "You don't have any notes."
        _waiting.update({"for": "clear", "since": time.time()})
        return f"Are you sure you want to delete all {n} notes?" if n != 1 else "Are you sure you want to delete your note?"

    # Adding is tried at the start of each sentence ("Let's try again. Take a note...")
    # and after filler words ("Now take a note...").
    starts = [0] + [m.end() for m in re.finditer(r"[.?!]\s+", text)]
    m = None
    for pos in starts:
        part = FILLER.sub("", text[pos:])
        m = ADD_TO.match(part) or ADD.match(part)
        if m:
            break

    if READ.search(text) and not m:
        if LAST_READ.search(text):        # "read my last note": just the newest one
            notes = load_notes()
            if not notes:
                return "You don't have any notes."
            return f"Your last note, from {when_said(notes[-1].get('time')) or 'earlier'}: {_spoken(notes[-1], speaker)}"
        return read_notes(speaker, everything=bool(READ_ALL.search(text)))

    if m:
        note = m.group("text").strip(" .,:?!")
        if not note:
            _waiting.update({"for": "text", "since": time.time()})
            return "Sure, what should the note say?"
        add_note(note, speaker)
        return "Noted."

    m = DELETE.match(FILLER.sub("", text))
    if m and re.search(r"\bnotes?\b", m.group("what"), re.IGNORECASE):
        return _delete(m.group("what"))
    return None
