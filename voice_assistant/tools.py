"""
tools.py - functions the assistant can call (tool calling).

The weather functions are Vince's, from his earlier local-ai-weather-agent
notebook. Only change: get_coordinates now raises a clear error when the city
isn't found (the API leaves out "results", which used to cause a KeyError).

To add a tool: write the function, describe it in TOOLS, add it to TOOL_FUNCTIONS.
"""

import datetime
import os
import re
import threading
import time

import requests
from dotenv import load_dotenv
from ddgs import DDGS
from tavily import TavilyClient

HOME_CITY = "Tampa"      # for weather questions that don't name a city

# API keys live in ~/voice-assistant/.env (TAVILY_API_KEY=...), never in the code.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))


#Define function to get coordinates based on city name entered
def get_coordinates(city):
    #Geocoding API endpoint
    city_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
    response = requests.get(city_url, timeout=10)
    response.raise_for_status()  # catches bad HTTP status codes (404, 500, etc.)
    result = response.json()
    if not result.get("results"):  # added: unknown city -> no "results" key
        raise ValueError(f"no place called {city} was found")
    coordinates = (result["results"][0]['latitude'], result["results"][0]['longitude'])
    return coordinates


#Define function to get temperature based on coordinates
def get_weather(latitude, longitude):
    #Open-meteo API endpoint
    weather_url = f"https://api.open-meteo.com/v1/forecast?latitude={latitude}&longitude={longitude}&current=temperature_2m&timezone=America%2FNew_York&forecast_days=1&temperature_unit=fahrenheit"
    response = requests.get(weather_url, timeout=10)
    response.raise_for_status()  # catches bad HTTP status codes (404, 500, etc.)
    temp = response.json()
    current_temp = temp['current']['temperature_2m']
    return current_temp


#Have one unified function which will pass to model as tool
def get_temperature(city):
    latitude, longitude = get_coordinates(city)
    temperature = get_weather(latitude, longitude)
    return temperature


# Safety net used by assistant.py BEFORE Qwen answers: for clear weather questions
# the code calls get_temperature itself and Qwen only words the answer. Tested
# Nov 19: "Is it hot in Miami?" got 0 of 4 tool calls; Qwen wrote things like
# "Use web_search to check..." as its spoken answer instead.
WEATHER_WORDS = re.compile(r"\b(weather|temperature|forecast|hot|cold|warm|chilly|freezing|"
                           r"jacket|coat|sweater|degrees)\b", re.IGNORECASE)
WEATHER_CONTEXT = re.compile(r"\b(outside|today|tonight|right now|now|in [A-Z]\w*|is it|"
                             r"how (hot|cold|warm)|what's the|what is the|do i need)\b", re.IGNORECASE)
NOT_WEATHER = re.compile(r"\b(of the|of a|of my|oven|water|body|fever|cpu|gpu|jetson|"
                         r"pool|fridge|freezer|coffee|tea|soup|room temperature)\b", re.IGNORECASE)


def weather_call_for(text):
    """A get_temperature call if the user clearly asked about the weather, else None."""
    if not WEATHER_WORDS.search(text) or not WEATHER_CONTEXT.search(text) or NOT_WEATHER.search(text):
        return None
    # the city: capitalised words after "in" (Whisper capitalises place names)
    m = re.search(r"\bin ((?:[A-Z][\w.'-]*)(?:,? (?:[A-Z][\w.'-]*))*)", text)
    city = m.group(1) if m else HOME_CITY
    return {"function": {"name": "get_temperature", "arguments": {"city": city}}}


# Was " (Answer in one or two short sentences, nothing else.)": once the result
# became a full sentence, Qwen read that note aloud (2 of 8). Not needed now.
WEATHER_NOTE = ""


def feels_like(temp):
    """Vince's guide. Decided here, not by Qwen: given the guide as text, Qwen
    still called 76 degrees "hot" 3 times out of 4 (Nov 19)."""
    if temp < 60:
        return "cold"
    if temp <= 80:
        return "comfortable"
    if temp <= 85:
        return "warm"
    return "hot"


def weather_for_qwen(city=""):
    """Vince's get_temperature, plus what Qwen needs to word the answer well.

    No city -> HOME_CITY (Qwen sometimes calls it without one).
    """
    city = city or HOME_CITY
    temp = get_temperature(city)
    try:
        verdict = f", which feels {feels_like(float(temp))}"
    except (TypeError, ValueError):
        verdict = ""
    return f"{temp} degrees Fahrenheit in {city}{verdict}." + WEATHER_NOTE


# ---------------------------------------------------------------- web search
# Based on Vince's Tavily and DuckDuckGo examples. Tavily is tried first because
# it returns a ready-made answer; if it fails for any reason (monthly free credits
# used up, no key, timeout, no connection) we fall back to DuckDuckGo via ddgs.

def tavily_search(query):
    client = TavilyClient(os.getenv("TAVILY_API_KEY"))  # raises if the key is missing
    response = client.search(
        query=query,
        search_depth="advanced",  # was "basic"; advanced finds better sources, costs 2 credits

        include_answer=True,
        include_favicon=False,
        include_usage=False,
        max_results=3,
        timeout=30,
    )
    if response.get("answer"):
        return response["answer"]
    # No summary answer: give Qwen the top results to summarise itself.
    return "\n".join(r["content"] for r in response.get("results", [])[:3])


def ddg_search(query):
    results = DDGS(timeout=10).text(query, max_results=3)
    if not results:
        raise ValueError(f"no results found for {query}")
    return "\n".join(f"{r['title']}: {r['body']}" for r in results)


def fill_in_years(query):
    """Swap 'last year', 'this year' etc. for real years; Qwen is unreliable at this."""
    year = datetime.date.today().year
    for words, value in (("last year", year - 1), ("previous year", year - 1),
                         ("this year", year), ("current year", year), ("next year", year + 1)):
        query = re.sub(words, str(value), query, flags=re.IGNORECASE)
    # Sports questions without a year ("What's the Jaguars' record?") found last
    # season's pages (13-4 instead of this season's), so add the current year.
    if SEASON_WORDS.search(query) and not re.search(r"\b(19|20)\d\d\b", query):
        query = f"{query.rstrip(' ?.!')} {year}"
    return query


SEASON_WORDS = re.compile(r"\b(record|standings|season|schedule|scores?|playoffs?|ranking|"
                          r"how (are|did|is) the \w+ (doing|do)|last (game|week|night))\b", re.IGNORECASE)


# Added after every search result: Qwen follows an instruction placed right after
# the results much better than the same rule in the system prompt (tested 4/4 vs 0/3).
# The last sentence stops it reading Tavily's whole summary aloud (Nov 19).
CONFLICT_NOTE = ("\n(Note: if these results disagree, answer with what Wikipedia or "
                 "major news outlets say, and do not mention the disagreement. Answer in one "
                 "or two short sentences with only what was asked, without naming your sources.)")


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
DATE = re.compile(r"\b(" + "|".join(MONTHS) + r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.? "
                  r"(\d{1,2})(?:st|nd|rd|th)?,? (\d{4})\b", re.IGNORECASE)


def label_dates(text):
    """Add "(today)", "(3 days ago)", "(in 2 months)" after dates in search results.

    Qwen can't compare dates: on November 19, 2026 it said GTA 6 "is not out yet, it
    comes out on November 19, 2026" even with today's date written next to it.
    """
    today = datetime.date.today()

    def label(m):
        name = m.group(1).lower()[:3]
        month = next(i for i, full in enumerate(MONTHS, 1) if full.startswith(name))
        try:
            d = datetime.date(int(m.group(3)), month, int(m.group(2)))
        except ValueError:
            return m.group(0)
        days = (d - today).days
        if days == 0:
            when = "today"
        elif abs(days) < 60:
            n = f"{abs(days)} day{'s' if abs(days) != 1 else ''}"
            when = f"{n} ago" if days < 0 else f"in {n}"
        else:
            n = round(abs(days) / 30.4)
            unit = f"{n} months" if n < 24 else f"{round(abs(days) / 365.25)} years"
            when = f"{unit} ago" if days < 0 else f"in {unit}"
        return f"{m.group(0)} ({when})"

    return DATE.sub(label, text)


def web_search(query):
    query = fill_in_years(query)
    try:
        result = tavily_search(query)
        print("[tavily]", end=" ", flush=True)
    except Exception as e:
        print(f"[tavily failed: {type(e).__name__}, using duckduckgo]", end=" ", flush=True)
        result = ddg_search(query)
    # Dates are labelled "(today)", "(3 days ago)"... An extra note saying labelled dates
    # "have already arrived" was tried and removed: no effect (GTA 6 still "not out
    # yet" 4/4, Nov 19).
    return label_dates(result) + CONFLICT_NOTE


# ---------------------------------------------------------------- timers
# Each timer is a threading.Timer running in the background. When one finishes
# it calls announce(message). assistant.py replaces announce with a function
# that mutes the mic, plays a chime and speaks the message.
# Timers only live in memory: restarting the assistant forgets them.
#
# Lesson from testing: Qwen is unreliable with timers. It gets numbers wrong
# ("five minutes" -> 1 minute), answers "cancel it" from memory, and once a few
# "Okay, timer set" replies are in the conversation it copies them WITHOUT
# calling set_timer, so no timer exists. So clear timer requests are handled by
# handle_timer_request() below: plain code with fixed replies, no Qwen at all.
# Qwen still has the timer tools for anything the code doesn't recognise.

announce = print          # replaced by assistant.py
_timers = []              # dicts: name, label, end (time.time()), thread
_timers_lock = threading.Lock()
_waiting_for_length = None    # label of a timer we asked "how long?" about, or None

ASK_LENGTH = "How long should the timer be?"
ASK_WHICH = "Which one should I cancel?"


def _number(value):
    """Qwen sometimes sends numbers as text ("5") or leaves them empty."""
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def say_duration(total_seconds):
    """3725 -> '1 hour, 2 minutes and 5 seconds' (written the way it is spoken)."""
    total = int(round(total_seconds))
    h, rest = divmod(total, 3600)
    m, s = divmod(rest, 60)
    parts = [f"{n} {unit}{'' if n == 1 else 's'}"
             for n, unit in ((h, "hour"), (m, "minute"), (s, "second")) if n]
    if not parts:
        return "0 seconds"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _clean_label(label):
    """'Pasta timer' -> 'pasta'; 'timer' or '' -> ''."""
    label = re.sub(r"\btimer\b", "", str(label or ""), flags=re.IGNORECASE)
    label = re.sub(r"^(the|my|a|an)\s+", "", " ".join(label.split()).lower())
    return label.strip(" .,!?")


def _timer_name(label, length):
    if not label:
        return f"timer for {length}"
    if label.startswith("to "):              # "to turn off the oven"
        return f"timer {label}"
    return f"{label} timer"


def _ring(timer):
    with _timers_lock:
        if timer not in _timers:      # cancelled at the last moment
            return
        _timers.remove(timer)
    announce(f"Your {timer['name']} is done!")


# These three return the sentence Jinx should say.

def set_timer(hours=0, minutes=0, seconds=0, label="", **extra):
    global _waiting_for_length
    label = _clean_label(label)
    total = _number(hours) * 3600 + _number(minutes) * 60 + _number(seconds)
    if total <= 0:
        _waiting_for_length = label
        return ASK_LENGTH
    if total > 24 * 3600:
        return "Sorry, timers can be at most 24 hours long."
    _waiting_for_length = None
    length = say_duration(total)
    name = _timer_name(label, length)
    timer = {"name": name, "label": label, "end": time.time() + total}
    timer["thread"] = threading.Timer(total, _ring, args=(timer,))
    timer["thread"].daemon = True
    with _timers_lock:
        _timers.append(timer)
    timer["thread"].start()
    if label.startswith("to "):
        return f"Okay, timer set for {length} {label}."
    return f"Okay, {label + ' timer' if label else 'timer'} set for {length}."


def check_timers():
    with _timers_lock:
        running = sorted(_timers, key=lambda t: t["end"])
    if not running:
        return "You don't have any timers running."
    now = time.time()
    parts = [f"the {t['name']} has {say_duration(max(t['end'] - now, 0))} left" for t in running]
    if len(parts) == 1:
        return "Your" + parts[0][3:] + "."
    return (f"You have {len(parts)} timers. " + ", ".join(parts[:-1]).capitalize()
            + ", and " + parts[-1] + ".")


def _find_timers(wanted):
    """Timers whose label ("pasta") or name ("timer for 5 minutes") matches."""
    wanted = _clean_label(wanted)
    return [t for t in _timers
            if (t["label"] and (wanted in t["label"] or t["label"] in wanted))
            or wanted in t["name"]
            or any(w in t["label"].split() for w in wanted.split() if len(w) > 2)]


def cancel_timer(label=""):
    wanted = _clean_label(label)
    with _timers_lock:
        if not _timers:
            return "There aren't any timers to cancel."
        if wanted in ("all", "both", "every", "everything", "all of them"):
            matches = list(_timers)
        elif wanted == "latest":
            matches = [_timers[-1]]
        elif wanted:
            matches = _find_timers(wanted)
            if not matches and len(_timers) == 1:
                matches = list(_timers)   # only one timer: that must be the one
        elif len(_timers) == 1:
            matches = list(_timers)
        else:
            matches = []
        if not matches:
            names = " and the ".join(t["name"] for t in _timers)
            return f"You have the {names}. {ASK_WHICH} You can also say all of them."
        for t in matches:
            t["thread"].cancel()
            _timers.remove(t)
    return "Okay, I cancelled the " + " and the ".join(t["name"] for t in matches) + "."


# ---- understanding timer requests in plain code

NUMBER_WORDS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
NUMBER_WORDS.update({"a": 1, "an": 1, "thirty": 30, "forty": 40, "fifty": 50,
                     "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90})
UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1}
UNIT = r"(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b"   # \b: "remind" isn't "min"
DURATION = r"(\d+(?:\.\d+)?) " + UNIT + r"( and (?:1|a) half)?\b"


def _words_to_digits(text):
    """'Twenty-five minutes and a half' -> '25 minutes and 1 half'"""
    text = text.lower().replace("-", " ")
    text = re.sub(r"\bhalf an? hour\b|\bhalf hour\b", "30 minutes", text)
    text = re.sub(r"\ba quarter of an hour\b|\bquarter (of an )?hour\b", "15 minutes", text)
    out = []
    for word in re.findall(r"\d+(?:\.\d+)?|[a-z']+|[^\sa-z\d]", text):
        n = NUMBER_WORDS.get(word)
        if n is not None and out and isinstance(out[-1], int) and out[-1] >= 20 \
                and out[-1] % 10 == 0 and 0 < n < 10:
            out[-1] += n                      # twenty five -> 25
        else:
            out.append(n if n is not None else word)
    return " ".join(str(w) for w in out)


def durations_said(text):
    """List of timer lengths (in seconds) the user said, e.g. 'an hour and a half' -> [5400].

    Returns None if the user mentioned time units but they couldn't be understood.
    """
    groups = _duration_groups(_words_to_digits(text))
    return groups if groups is None else [secs for _, _, secs in groups]


def _duration_groups(t):
    """[(start, end, seconds)] for each length in already-converted text t (or None)."""
    if not re.search(r"\b" + UNIT, t):
        return []
    found = []          # (start, end, seconds)
    for m in re.finditer(DURATION, t):
        secs = float(m.group(1)) * UNIT_SECONDS[m.group(2)[0]]
        if m.group(3):
            secs *= 1 + 0.5 / float(m.group(1))   # "1 hour and a half"
        found.append((m.start(), m.end(), secs))
    if not found:
        return None
    # "1 hour and 30 minutes" is ONE length: join parts with only "and"/"," between them
    groups = []
    for start, end, secs in found:
        if groups and re.fullmatch(r"[\s,]*(and)?\s*", t[groups[-1][1]:start]):
            groups[-1] = (groups[-1][0], end, groups[-1][2] + secs)
        else:
            groups.append((start, end, secs))
    return groups


def split_timers(text):
    """'a pasta timer for 12 minutes and a rice timer for 20 minutes'
    -> [(720, 'pasta'), (1200, 'rice')]"""
    t = _words_to_digits(text)
    groups = _duration_groups(t) or []
    cuts = [0]
    for (_, end, _), (start, _, _) in zip(groups, groups[1:]):
        between = t[end:start]
        m = re.search(r"(,|\band\b)(?!.*(,|\band\b))", between)     # last "and" between them
        cuts.append(end + (m.start() if m else 0))
    cuts.append(len(t))
    timers = []
    for (_, _, secs), a, b in zip(groups, cuts, cuts[1:]):
        part = t[a:b]
        label = label_said(part)
        if not label:     # "rice for 20 minutes": the leftover words name it
            rest = re.sub(DURATION, " ", part)
            words = [w for w in re.findall(r"[a-z']+", rest) if w not in FILLER]
            label = " ".join(words[:2])
        timers.append((secs, label))
    return timers


FILLER = set("""a an the my our some me us it this that please now thanks thank you okay ok
    jinx hey can could would will just one another new timer timers set start make create
    put add for of on to and with i want need""".split())


def label_said(text):
    """What the timer is for: 'pasta', 'cookies', or 'to turn off the oven' ('' if none)."""
    t = _words_to_digits(text)
    t = re.sub(r"(\b(for|of|in) )?(" + DURATION + r"[\s,]*(and )?)+", " ", t)   # drop the length
    t = re.sub(r"[^\w' ]", " ", t)
    m = re.search(r"\bto ((?!be\b)[a-z' ]+)", t)                  # "to turn off the oven"
    if m:
        return "to " + " ".join(m.group(1).split())
    m = re.search(r"\b([a-z]+) timer\b", t)                         # "pasta timer"
    if m and m.group(1) not in FILLER and not m.group(1).isdigit():
        return m.group(1)
    m = re.search(r"\bfor ((?:[a-z']+ ?){1,3})", t)                  # "for the eggs"
    if m:
        words = [w for w in m.group(1).split() if w not in FILLER]
        return " ".join(words[:2])
    return ""


TIMER_WORD = re.compile(r"\btimers?\b|\bremind me\b", re.IGNORECASE)
CANCEL_VERB = re.compile(r"\b(cancel|stop|delete|remove|kill)\b", re.IGNORECASE)
# "cancel" etc. only counts when it points at a timer: "turn off the oven" is not a cancel.
CANCEL = re.compile(r"\b(cancel|stop|delete|remove|clear|turn off|switch off|kill|get rid of)"
                    r"\b(?:\s+\w+){0,3}?\s+(timers?|it|that|them|both|all|everything|one)\b"
                    r"|\b(cancel|stop|delete|remove|kill)\s+(it|that|them|both|all)\b",
                    re.IGNORECASE)
CHECK = re.compile(r"\b(how (much|long)|left|remaining|what timers?|which timers?|any timers?|"
                   r"timers? (are )?(running|going))\b", re.IGNORECASE)
# only when that's the whole question: not "how much time is left before the election?"
TIME_LEFT = re.compile(r"(how (much time|long)( is| has)?( it| there)?( got)? left|time left)\W*$",
                       re.IGNORECASE)
SET = re.compile(r"\b(set|start|make|create|put|add)\b|\b(another|new) (timer|one)\b",
                 re.IGNORECASE)


def handle_timer_request(text, last_reply=""):
    """If the user clearly asked something about timers, do it and return what to say.

    Returns None for anything else (the normal Qwen path handles it).
    last_reply is Jinx's previous answer, to understand replies like "10 seconds"
    after "How long should the timer be?".
    """
    global _waiting_for_length
    lengths = durations_said(text)
    mentions_timer = TIMER_WORD.search(text)
    with _timers_lock:
        running = bool(_timers)

    # answering "How long should the timer be?"
    if ASK_LENGTH in last_reply and lengths and len(lengths) == 1 and not CANCEL.search(text):
        label = label_said(text) or _waiting_for_length or ""
        return set_timer(seconds=lengths[0], label=label)
    _waiting_for_length = None

    # answering "Which one should I cancel?" (only if it names a timer, or says all)
    if ASK_WHICH in last_reply and running:
        label = _cancel_label(text)
        if label == "all" or (label and _find_timers(label)):
            return cancel_timer(label)

    # "cancel the rice": a cancel word plus the name of a running timer
    named_timer = (running and CANCEL_VERB.search(text) and _cancel_label(text) not in ("", "latest")
                   and _find_timers(_cancel_label(text)))
    if (CANCEL.search(text) and (mentions_timer or running)) or named_timer:
        reply = cancel_timer(_cancel_label(text))
        if SET.search(text) and lengths and len(lengths) == 1:     # "...and set one for 45 minutes"
            reply += " " + set_timer(seconds=lengths[0], label=label_said(text))
        return reply

    if TIME_LEFT.search(text):
        return check_timers()         # "how much time is left?"

    if not mentions_timer:
        return None                   # e.g. "remind me in 5 minutes": let Qwen try

    if CHECK.search(text) and not SET.search(text):
        return check_timers()

    if SET.search(text) or lengths or re.search(r"\bremind me\b", text, re.IGNORECASE):
        if lengths is None:
            return None               # a length we can't understand: Qwen tries
        if len(lengths) > 1:          # "a pasta timer for 12 minutes and a rice timer for 20"
            return " ".join(set_timer(seconds=secs, label=label) for secs, label in split_timers(text))
        return set_timer(seconds=lengths[0] if lengths else 0, label=label_said(text))
    return None


CANCEL_FILLER = FILLER | set("""cancel stop delete remove clear turn off switch kill get rid
    of never mind actually instead""".split())


def _cancel_label(text):
    t = re.split(r"\b(and )?(set|start|make)\b", text.lower())[0]     # before "and set one..."
    words = [w for w in re.findall(r"[a-z']+|\d+", _words_to_digits(t)) if w not in CANCEL_FILLER]
    if any(w in ("all", "both", "every", "everything") for w in words):
        return "all"
    if not words and re.search(r"\b(it|that|this)\b", t):
        return "latest"               # "cancel that" = the timer set most recently
    return " ".join(words)


def fix_timer_call(call, user_text):
    """When Qwen calls set_timer itself: use the length the user actually said."""
    if call["function"]["name"] != "set_timer":
        return
    lengths = durations_said(user_text)
    if lengths is None or len(lengths) > 1:
        return                         # unclear, or several timers at once: trust Qwen
    args = dict(call["function"].get("arguments") or {})
    for unit in ("hours", "minutes", "seconds"):
        args.pop(unit, None)
    args["seconds"] = lengths[0] if lengths else 0    # no length said -> ask for one
    call["function"]["arguments"] = args


# When Qwen calls a timer tool, the reply is ready-made; tell it to just say it.
SAY_THIS = " (Tell the user exactly this and nothing else.)"


def _for_qwen(func):
    return lambda **args: func(**args) + SAY_THIS


# ---------------------------------------------------------------- tool list

# What Qwen is told about each tool (Ollama / OpenAI "function" format).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_temperature",
            # A noun phrase on purpose: starting with "Get the current weather..." made
            # Qwen say that sentence aloud instead of calling the tool (Nov 19).
            "description": ("Current weather (temperature in degrees Fahrenheit) for a city. "
                            "Call this for any question about weather, temperature, or whether "
                            f"it is hot or cold. If no city is given, use {HOME_CITY}, where "
                            "Vince lives."),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, for example Boston"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": ("Search the web. Use this for news, current events, recent facts, "
                            "or anything you are not sure about."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for, as a short search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": ("Start a countdown timer that rings when it is done. Give its "
                            "length using hours, minutes and seconds."),
            "parameters": {
                "type": "object",
                "properties": {
                    "hours": {"type": "number", "description": "Number of hours (0 if none)"},
                    "minutes": {"type": "number", "description": "Number of minutes (0 if none)"},
                    "seconds": {"type": "number", "description": "Number of seconds (0 if none)"},
                    "label": {"type": "string",
                              "description": "What the timer is for, e.g. pasta. Empty if not said."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_timers",
            "description": "Find out which timers are running and how much time is left on each.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_timer",
            "description": "Cancel (stop) a running timer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string",
                              "description": ("Which timer, e.g. pasta. 'all' cancels every timer. "
                                              "Empty if the user did not say which.")},
                },
                "required": [],
            },
        },
    },
]

# Tool name (as Qwen calls it) -> the Python function that runs it.
TOOL_FUNCTIONS = {
    "get_temperature": weather_for_qwen,
    "web_search": web_search,
    "set_timer": _for_qwen(set_timer),
    "check_timers": _for_qwen(check_timers),
    "cancel_timer": _for_qwen(cancel_timer),
}


def run_tool(call):
    """Run one tool call from Qwen and return the result as text for Qwen to read."""
    name = call["function"]["name"]
    args = call["function"].get("arguments") or {}
    print(f"\n  [tool: {name}({args})]", end=" ", flush=True)
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return f"Error: there is no tool called {name}."
    try:
        return str(func(**args))
    except Exception as e:
        return f"Error running {name}: {e}"
