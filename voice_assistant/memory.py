"""
memory.py - Jinx's permanent memory: facts about Vince kept in memory.json.

memory.json is a plain list of sentences, written about Vince by name:
    ["Vince built Jinx and is her creator.", "Vince is allergic to nuts."]
You can edit it by hand (check it afterwards with: python3 -m json.tool memory.json).

Every turn, the facts are added to Jinx's instructions (prompt_text), so she can
use them in any answer. Facts are only saved or deleted when Vince asks outright:
"remember that...", "don't forget...", "forget that...". ("Make a note..." goes to
notes.py instead: a to-do list, not a fact about Vince.) That is caught by plain
code in handle_memory_request(), like timers, so it doesn't depend on Qwen.
"""

import json
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
MEMORY_FILE = os.path.join(HERE, "memory.json")
USER = "Vince"
# Every fact goes into every prompt, so keep the total within Qwen's window
# (num_ctx 4096 in assistant.py, shared with 12 exchanges of conversation). 15 facts (Nov 19) = about 1,100 characters and
# the prompt was ~1,030 tokens; 2,500 characters leaves room for the conversation
# and search results. To allow more, raise num_ctx (each +1024 tokens = ~37 MB RAM).
MAX_CHARS = 2500


# ---------------------------------------------------------------- the file

def load_memories():
    """Return the saved facts as a list of strings ([] if there's no file yet)."""
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE) as f:
        return [str(fact) for fact in json.load(f)]


def _write(facts):
    # Keep the previous version as memory.json.bak, in case a fact is deleted by mistake.
    if os.path.exists(MEMORY_FILE):
        shutil.copy(MEMORY_FILE, MEMORY_FILE + ".bak")
    with open(MEMORY_FILE, "w") as f:
        json.dump(facts, f, indent=2, ensure_ascii=False)
        f.write("\n")


def save_memory(fact):
    """Add one fact to memory.json, keeping the ones already there."""
    facts = load_memories()
    facts.append(fact)
    _write(facts)


def forget_memory(fact):
    """Remove that exact fact from memory.json."""
    _write([f for f in load_memories() if f != fact])


def prompt_text(speaker=USER):
    """The part of Jinx's instructions that lists what she knows about Vince.

    speaker: who is talking (people.py). For anyone else, the notes are about
    Vince in the third person and Jinx calls him "Vince", not "you".
    """
    try:
        facts = load_memories()
    except (OSError, ValueError) as e:      # e.g. a typo after hand-editing the file
        print(f"  (memory.json could not be read: {e})")
        return ""
    if not facts:
        return ""
    if speaker != USER:
        # Notes written to Jinx as "you" ("Vince built you... the answer is 'you did,
        # Vince'") only make sense when Vince is talking. With a guest, they made Qwen
        # answer "You did, Vince" to them; the identity line covers who built her.
        facts = [f for f in facts if not re.search(r"\byou\b", f, re.IGNORECASE)]
    lines = "\n".join(f"- {f}" for f in facts)
    # The short rule goes right AFTER the list (before it, Qwen said "Vince's" instead
    # of "your"). The notes themselves go at the START of the system prompt: placed
    # at the end, they pushed out the tool rules and Qwen stopped using the weather
    # tool (2 of 12 vs 11 of 12, tested Nov 19). "Don't say where you know it from"
    # stops "Based on the information you provided..." (3/24 -> 0/24).
    if speaker != USER:
        return (f"Notes about {USER}, who built you (these are about {USER}, not about you "
                f"or about {speaker}):\n{lines}\n"
                f"Answer questions about {USER} from these notes, calling him '{USER}', "
                f"and keep it brief. Don't say where you know it from.")
    return (f"Notes about {USER}, the person you are talking to (these are about him, "
            f"not about you):\n{lines}\n"
            f"Answer questions about him from these notes, speaking to him as 'you', "
            f"and keep it brief. Don't say where you know it from.")


# ---------------------------------------------------------------- rewording
# "I'm allergic to nuts" is saved as "Vince is allergic to nuts" (like the facts
# in memory.json) and read back to Vince as "you're allergic to nuts".

TO_THIRD = {"i'm": f"{USER} is", "im": f"{USER} is", "i've": f"{USER} has",
            "i'll": f"{USER} will", "i'd": f"{USER} would", "my": f"{USER}'s",
            "mine": f"{USER}'s", "me": USER, "myself": USER, "i": USER,
            # "we" could be Vince and anyone, so it just becomes Vince
            "we're": f"{USER} is", "we've": f"{USER} has", "our": f"{USER}'s", "us": USER}
I_VERBS = {"am": "is", "have": "has", "do": "does", "don't": "doesn't", "go": "goes",
           "was": "was", "can": "can", "can't": "can't", "will": "will", "would": "would",
           "should": "should", "could": "could", "did": "did", "didn't": "didn't",
           "must": "must", "might": "might", "won't": "won't", "wasn't": "wasn't"}
ADVERBS = {"really", "also", "just", "never", "always", "usually", "still", "actually",
           "often", "sometimes", "absolutely", "kind", "sort", "only", "already"}


def _third_person_verb(word):
    w = word.lower()
    if w in I_VERBS:
        return I_VERBS[w]
    if w.endswith("ed") or w.endswith("s"):
        return word                       # "I moved", "I was": no change needed
    if re.search(r"(ch|sh|x|o)$", w):
        return word + "es"                # watch -> watches
    if re.search(r"[^aeiou]y$", w):
        return word[:-1] + "ies"          # study -> studies
    return word + "s"                     # like -> likes


def to_third_person(text):
    """'I really like sushi and my dog is Rex' -> 'Vince really likes sushi and Vince's dog is Rex'"""
    words = text.split()
    out, i = [], 0
    while i < len(words):
        word = words[i]
        core = word.strip(".,!?").lower()
        tail = word[len(word.rstrip(".,!?")):]
        if core in ("i", "we") and i + 1 < len(words):
            out.append(USER)
            j = i + 1
            while j < len(words) and words[j].lower() in ADVERBS:   # "I really like"
                out.append(words[j])
                j += 1
            if j < len(words):
                nxt = words[j]
                ntail = nxt[len(nxt.rstrip(".,!?")):]
                out.append(_third_person_verb(nxt.rstrip(".,!?")) + ntail)
                i = j + 1
            else:
                i = j
            continue
        if core in TO_THIRD:
            out.append(TO_THIRD[core] + tail)
        else:
            out.append(word)
        i += 1
    fact = " ".join(out)
    return fact[0].upper() + fact[1:] if fact else fact


TO_SECOND = {"i": "you", "i'm": "you're", "im": "you're", "i've": "you've", "i'll": "you'll",
             "i'd": "you'd", "my": "your", "mine": "yours", "me": "you", "myself": "yourself",
             "am": "are", "was": "were", "our": "your", "we": "you", "we're": "you're",
             "us": "you"}


def to_second_person(text):
    """'I'm allergic to nuts' -> "you're allergic to nuts" (for Jinx's confirmation)."""
    out = []
    for word in text.split():
        core = word.rstrip(".,!?")
        tail = word[len(core):]
        out.append(TO_SECOND.get(core.lower(), core) + tail)
    return " ".join(out)


# ---------------------------------------------------------------- requests

REMEMBER = re.compile(
    r"^\W*(?:(?:hey |okay |ok )?jinx\W+)?(?:please |can you |could you |i want you to |"
    r"i need you to )?(?:remember|don't forget|do not forget|keep in mind)"
    r"(?: that| this)?\W*(?P<fact>.+)$", re.IGNORECASE)
FORGET = re.compile(
    r"^\W*(?:(?:hey |okay |ok )?jinx\W+)?(?:please |can you |could you )?"
    r"(?:forget|delete the memory|remove the memory)(?: that| about| the fact that)?\W+(?P<what>.+)$",
    re.IGNORECASE)
QUESTION_START = re.compile(r"^(what|who|when|where|why|how|which|if|whether|anything|everything)\b",
                            re.IGNORECASE)
NOT_A_FACT = {"it", "that", "this", "about it", "everything", "all that"}
STOP_WORDS = set("""the a an is are was were of to and in on for at my me i i'm you your his
    her he she it that this vince vince's named name called has have with who""".split())


def _content_words(text):
    return {w for w in re.findall(r"[a-z0-9']+", text.lower().replace("'s ", " "))
            if w not in STOP_WORDS}


def handle_memory_request(text, speaker=USER):
    """If Vince asked to remember or forget something, do it and return what to say.

    Returns None for anything else (the normal Qwen path handles it, using the
    facts in the system prompt for questions like "what's my dog's name?").
    """
    m = REMEMBER.match(text.strip())
    if m and speaker != USER:
        # Guests can't add to (or delete from) Vince's notes: "I'm allergic to
        # cats" from a friend would be saved as "Vince is allergic to cats".
        fact = m.group("fact").strip(" .!?,")
        if not (QUESTION_START.match(fact) or re.match(r"\W*do you remember", text, re.IGNORECASE)):
            return f"Sorry {speaker}, I only keep notes about {USER} for now."
        m = None
    if m:
        fact = m.group("fact").strip(" .!?,")
        if QUESTION_START.match(fact) or re.match(r"\W*do you remember", text, re.IGNORECASE):
            return None                   # "remember what my dog is called?" is a question
        if fact.lower() in NOT_A_FACT or len(fact.split()) < 2:
            return None
        if fact.lower().startswith("to "):              # "remember to buy milk"
            rest = to_third_person(fact[3:])
            saved = f"{USER} needs to {rest[:1].lower()}{rest[1:]}"
            said = f"you need {to_second_person(fact)}"
        else:
            saved = to_third_person(fact)
            said = to_second_person(fact)
        facts = load_memories()
        if any(saved.lower().rstrip(".") == f.lower().rstrip(".") for f in facts):
            return "I already know that."
        if sum(len(f) for f in facts) + len(saved) > MAX_CHARS:
            return "Sorry, my memory is full. Ask me to forget something first."
        save_memory(saved)
        return f"Okay, I'll remember that {said}."

    m = FORGET.match(text.strip())
    if m and speaker != USER and m.group("what").strip(" .!?,").lower() not in NOT_A_FACT:
        return f"Sorry {speaker}, only {USER} can change my notes."
    if m:
        what = m.group("what").strip(" .!?,")
        if what.lower() in NOT_A_FACT:
            return None                   # "forget it" = never mind
        wanted = _content_words(to_third_person(what)) | _content_words(what)
        if not wanted:
            return None
        scored = []
        for fact in load_memories():
            overlap = len(wanted & _content_words(fact))
            if overlap:
                scored.append((overlap, fact))
        scored.sort(reverse=True)
        if not scored or scored[0][0] < max(1, len(wanted) // 2):
            return "I couldn't find a memory like that."
        if len(scored) > 1 and scored[1][0] == scored[0][0]:
            options = " Or: ".join(f for _, f in scored[:2])
            return f"Which one should I forget? {options}"
        forget_memory(scored[0][1])
        return f"Okay, I've forgotten this: {scored[0][1]}"
    return None
