"""
people.py - who Jinx is talking to right now.

Jinx assumes it's Vince unless someone says otherwise:
    "Hi Jinx, I'm Maya"        -> talking to Maya
    "This is my friend Sam"        -> talking to Sam (Vince introducing him)
    "It's Vince" / "I'm Vince again" -> back to Vince
After IDLE_MINUTES with nobody talking, it goes back to Vince.

Like timers and memory, this is plain code: Qwen is never asked to work out who
is speaking, it is just told (identity() goes at the top of its instructions).
"""

import re
import time

import memory

OWNER = memory.USER          # "Vince"
IDLE_MINUTES = 10

current = OWNER              # who is talking now
_last_heard = time.time()

# "I'm Maya", "my name is Sam", "this is Maya", "it's Alex here",
# "this is my friend Sam", "meet my girlfriend Maya"
_RELATION = r"(?:my |vince's )?(?:friend|girlfriend|boyfriend|wife|husband|partner|brother|sister|" \
            r"mom|mother|dad|father|cousin|roommate|neighbor|neighbour|coworker|colleague)"
INTRO = re.compile(
    r"^\W*(?i:(?:(?:hi|hey|hello|good (?:morning|afternoon|evening))\W+)?(?:jinx\W+)?"
    r"(?:(?:hi|hey|hello)\W+)?"
    r"(?:i'm|i am|my name is|this is|it's|it is|meet|say hi to|say hello to)\s+"
    r"(?:" + _RELATION + r"\s+)?)"
    r"(?P<name>[A-Z][a-z]+)(?i:\s+(?:again|here|now))?"
    r"(?P<rest>.*)$")
# Words Whisper might capitalise at the start that aren't names ("It's Cold").
NOT_NAMES = {"Jinx", "Me", "Just", "Back", "Here", "Not", "Good", "Fine", "Okay", "Ok", "So",
             "Really", "Very", "Going", "Done", "Sorry", "Cold", "Hot", "Warm", "The", "A", "An",
             "Only", "Still", "Also", "Your", "My", "Bored", "Hungry", "Tired", "Home"}


def is_owner():
    return current == OWNER


def heard_someone():
    """Call on every turn: after IDLE_MINUTES of quiet, assume it's Vince again.
    Returns True if it switched back (so assistant.py can clear the conversation)."""
    global current, _last_heard
    switched = False
    if current != OWNER and time.time() - _last_heard > IDLE_MINUTES * 60:
        print(f"  (nobody talked for {IDLE_MINUTES} minutes: assuming it's {OWNER} again)")
        current = OWNER
        switched = True
    _last_heard = time.time()
    return switched


def check_intro(text):
    """If someone said who they are, switch to them.

    Returns (switched, reply). reply is a fixed greeting when the sentence was
    ONLY an introduction; if they also asked something ("I'm Maya, what's
    the weather?"), reply is None and Qwen answers as usual.
    """
    global current
    m = INTRO.match(text.strip())
    if not m or m.group("name") in NOT_NAMES:
        return False, None
    name = m.group("name")
    rest = m.group("rest").strip(" .,!?")
    # "I'm Maya" yes; "I'm Vince's girlfriend Maya" is caught by _RELATION.
    # But "I'm Going to..." / "this is Tampa weather..." are not introductions:
    if rest and not re.match(r"^(and|,|what|who|how|can|could|would|will|is|are|do|tell|"
                             r"set|remind|play|i|i'm|nice|good|hi|hello)\b", rest, re.IGNORECASE):
        return False, None
    switched = name != current
    current = name
    if not switched:
        reply = None if rest else f"Hi {name}!"
    elif name == OWNER:
        reply = None if rest else f"Welcome back, {OWNER}."
        print(f"  (talking to {OWNER} again)")
    else:
        known = any(re.search(rf"\b{name}\b", f) for f in memory.load_memories())
        reply = None if rest else (f"Hi {name}!" if known else f"Hi {name}, nice to meet you!")
        print(f"  (now talking to {name}, not {OWNER})")
    return switched, reply


def identity():
    """The first line of Jinx's instructions: who she is and who is talking."""
    if is_owner():
        return (f"You are Jinx, an AI voice assistant, and the person talking to you is {OWNER}, "
                f"who built you. Say 'I' for yourself and 'you' for {OWNER}.")
    # Tested Nov 19 against 3 other wordings: 25/27 right, vs 15/27 for the first try
    # (which got "Vince built you" and "What's my name?" -> "You are Jinx").
    return (f"You are Jinx, an AI voice assistant that {OWNER} built. You are now talking to "
            f"{current}, not {OWNER}. Call {current} 'you' and call {OWNER} '{OWNER}'. "
            f"Anything the notes say about {current} is about the person talking to you.")


# "Who built you?" is answered here, not by Qwen: with the note "the answer is 'you
# did, Vince'" it still said "I did, Vince" in 2 of 4 runs (Nov 19).
CREATOR_Q = re.compile(r"^\W*(?:(?:hey |okay |ok )?jinx\W+)?(?:so |and |remind me,? )?"
                       r"who (?:built|made|created|programmed|designed|invented) you"
                       r"(?: again)?\W*$", re.IGNORECASE)


def creator_reply(text):
    if not CREATOR_Q.match(text.strip()):
        return None
    return "You did!" if is_owner() else f"{OWNER} built me."
