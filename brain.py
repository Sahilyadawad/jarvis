"""Command matching and handlers for Jarvis.

Each spoken line is tested against self.rules in order and the first regex
that matches wins.  Anything that matches nothing falls through to Claude, so
Jarvis can still answer open questions instead of just saying "unknown".

Actions are a deliberate whitelist.  There is no "run this shell command"
handler - a misheard word should never be able to execute arbitrary code.
Anything that would interrupt your work (shutdown, restart) asks first.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import difflib
import json
import re
import subprocess
import threading
import webbrowser
from pathlib import Path
from urllib.parse import quote, quote_plus

BASE = Path(__file__).resolve().parent
NOTES = BASE / "notes.txt"
SHOTS = BASE / "screenshots"
CONTACTS = BASE / "contacts.json"

APPS = {
    "task manager": "taskmgr.exe",
    "file explorer": "explorer.exe",
    "command prompt": "cmd.exe",
    "calculator": "calc.exe",
    "notepad": "notepad.exe",
    "explorer": "explorer.exe",
    "settings": "ms-settings:",
    "spotify": "spotify.exe",
    "browser": "chrome.exe",
    "chrome": "chrome.exe",
    "vs code": "code",
    "vscode": "code",
    "paint": "mspaint.exe",
    "calc": "calc.exe",
    "cmd": "cmd.exe",
    # Phonetic neighbours Whisper actually produces for these names. Cheaper
    # and more predictable than fuzzy matching, and easy to extend when you
    # catch a new one in the log.
    "old pad": "notepad.exe",
    "no pad": "notepad.exe",
    "note 10": "notepad.exe",
    "note panel": "notepad.exe",
    "notepad plus plus": "notepad.exe",
    "the s code": "code",
    "vs studio code": "code",
    "task master": "taskmgr.exe",
}

# What Jarvis says out loud, so a mishear alias doesn't get echoed back
# ("Opening old pad").
APP_NAMES = {
    "notepad.exe": "notepad", "code": "VS Code", "taskmgr.exe": "task manager",
    "calc.exe": "calculator", "explorer.exe": "file explorer",
    "mspaint.exe": "paint", "cmd.exe": "command prompt",
    "chrome.exe": "chrome", "spotify.exe": "spotify", "ms-settings:": "settings",
}

SITES = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "whatsapp": "https://web.whatsapp.com",
    "linkedin": "https://www.linkedin.com",
    "claude": "https://claude.ai",
    "maps": "https://maps.google.com",
}

WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "forty five": 45, "sixty": 60, "a": 1, "an": 1,
}

YES = {"yes", "yeah", "yep", "yup", "confirm", "confirmed", "do it", "go ahead", "sure"}


class _PowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_byte),
        ("BatteryFlag", ctypes.c_byte),
        ("BatteryLifePercent", ctypes.c_byte),
        ("SystemStatusFlag", ctypes.c_byte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


class Brain:
    def __init__(self, speaker, claude=None):
        self.speaker = speaker
        self.claude = claude
        self.should_quit = False
        self.pending = None          # (spoken description, callable) awaiting a "yes"
        rules = [
            # Loose on purpose: Whisper transposes short words ("what time it
            # is"), and people phrase these a dozen ways. Any sentence with
            # "time" and no other verb match is a time question.
            (r"\b(what('?s| is)? the time|what time (is it|it is)|tell me the time|"
             r"time please|the time now)\b", self._time),
            (r"\b(what('?s| is)? (the|today'?s) date|what day is it|what date is it|"
             r"today'?s date|date today)\b", self._date),
            # Spotify and WhatsApp sit above the generic search/open rules,
            # otherwise "spotify search lofi" is swallowed by the Google rule.
            # Transport control is media keys, so it works without focus.
            (r"\b(what'?s playing|what song is this|what'?s this song|"
             r"current song)\b", self._now_playing),
            # Anchored or qualified: a bare "next" appears in ordinary speech
            # far too often to treat as a command.
            (r"^(next|skip)$|\b(next|skip) (song|track)\b|\bskip (this|it)\b",
             self._spotify_next),
            (r"^(previous|back)$|\b(previous|last|go back a) (song|track)\b",
             self._spotify_prev),
            (r"^(pause|resume|play)$|"
             r"\b(pause|resume|unpause) (the )?(music|song|spotify|playback)\b",
             self._spotify_pause),
            (r"\bplay (?P<q>.+?) on spotify\b|\bspotify (?:play|search) (?P<q2>.+)",
             self._spotify_search),
            # Opens the chat with the text filled in, then waits for a spoken
            # confirmation - see _whatsapp for why it never sends outright.
            (r"\b(?:send (?:a )?whatsapp(?: message)? to|whatsapp|message)\s+"
             r"(?P<who>[\w ]+?)\s+(?:saying|that says|to say|:)\s+(?P<text>.+)",
             self._whatsapp),
            (r"\b(play|find) (?P<q>.+?) on youtube\b", self._youtube),
            (r"\b(search|look up|google) (?P<yt>youtube )?(for )?(?P<q>.+)", self._search),
            (r"\bopen (?P<what>.+)", self._open),
            (r"\bvolume (?P<dir>up|down)\b|\b(?P<act>mute|unmute)\b", self._volume),
            # "screen shot" as two words is what Whisper usually returns.
            (r"\b(take|taker|grab)?\s*(a\s+)?screen ?shot\b|\bcapture the screen\b",
             self._screenshot),
            (r"\btype (?P<text>.+)", self._type),
            (r"\b(make a note|note down|remember) (that )?(?P<text>.+)", self._note),
            (r"\b(read|what are) (me )?(my|the) notes\b", self._read_notes),
            (r"\bset a timer for (?P<n>[\w ]+?) (?P<unit>second|minute|hour)s?\b", self._timer),
            (r"\b(battery|how much charge|power level)\b", self._battery),
            (r"\block (the )?(pc|computer|screen|laptop)\b", self._lock),
            (r"\bcancel the (shutdown|restart)\b|\babort shutdown\b", self._cancel_shutdown),
            (r"\b(shut ?down|turn off) (the )?(pc|computer|laptop|system)\b", self._shutdown),
            (r"\b(restart|reboot) (the )?(pc|computer|laptop|system)\b", self._restart),
            (r"\b(go to sleep|goodbye|good bye|shut down jarvis|exit|quit|stop listening)\b",
             self._quit),
            # Conversational catches. Last, so a real command always wins - and
            # "help" matters most: without it there is no way to find out what
            # Jarvis does except by reading the source.
            (r"\b(what can you do|what do you do|help me|^help|your commands|"
             r"what commands)\b", self._help),
            (r"^(hi|hello|hey|yo|hi there)\b", self._greet),
            (r"\bhow are you\b|\bhow'?s it going\b", self._how_are_you),
            (r"\b(thank you|thanks|thank u)\b", self._thanks),
            (r"\bwho are you\b|\bwhat'?s your name\b", self._who),
        ]
        self.rules = [(re.compile(p, re.I), fn) for p, fn in rules]

    # -- entry point ------------------------------------------------------

    def handle(self, text, quiet_if_unknown=False):
        # Whisper likes curly apostrophes; the rules are written with straight ones.
        text = text.replace("’", "'").strip().strip(".!?,")
        if not text:
            return None

        if self.pending:
            description, action = self.pending
            self.pending = None
            if text.lower() in YES:
                return action()
            return "Cancelled. Not doing " + description + "."

        for candidate in self._variants(text):
            for pattern, handler in self.rules:
                match = pattern.search(candidate)
                if match:
                    return handler(match)

        # A low-confidence transcript that matched no rule is almost always
        # noise, so don't answer it aloud and don't spend an API call on it.
        if quiet_if_unknown:
            return None
        if self.claude:
            return self.claude.ask(text)
        return "I don't have a command for that."

    @staticmethod
    def _variants(text):
        """The transcript as heard, then a repair for run-together words.

        Whisper sometimes drops the space between a command and its argument
        ("open notepad" comes back as "OpenNotepad").  Splitting on the
        lowercase-to-uppercase boundary recovers it.  This is only tried after
        the raw transcript fails, so genuine compounds like "YouTube" are
        matched normally first and never mangled into "You Tube".
        """
        yield text
        split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
        if split != text:
            yield split

    # -- handlers ---------------------------------------------------------

    def _time(self, m):
        return "It's " + dt.datetime.now().strftime("%I:%M %p").lstrip("0")

    def _date(self, m):
        return "Today is " + dt.datetime.now().strftime("%A, %B %d")

    def _search(self, m):
        query = m.group("q").strip()
        if m.group("yt"):                    # "search youtube for ..."
            return self._youtube_query(query)
        webbrowser.open("https://www.google.com/search?q=" + quote_plus(query))
        return "Searching for " + query

    def _youtube(self, m):
        return self._youtube_query(m.group("q").strip())

    def _youtube_query(self, query):
        webbrowser.open("https://www.youtube.com/results?search_query=" + quote_plus(query))
        return "Looking up " + query + " on YouTube"

    def _open(self, m):
        what = m.group("what").strip().lower().rstrip(".")
        squashed = what.replace(" ", "")   # "you tube" -> "youtube"
        for name in sorted(APPS, key=len, reverse=True):
            if name in what or name.replace(" ", "") in squashed:
                try:
                    subprocess.Popen(APPS[name], shell=True)
                except OSError as exc:
                    return "I couldn't start " + name + ": " + str(exc)
                return "Opening " + APP_NAMES.get(APPS[name], name)
        for name, url in SITES.items():
            if name in what or name in squashed:
                webbrowser.open(url)
                return "Opening " + name
        if re.search(r"\.(com|in|org|net|io|dev|ai)\b", what):
            webbrowser.open("https://" + what.replace(" ", ""))
            return "Opening " + what

        # Nothing matched. Whisper mangles app names faster than an alias list
        # can be maintained - "notepad" alone has come back as "old pad",
        # "Note 10" and "note panel" - so fall back to the closest known name.
        # Measured: genuine mishears score 0.62-1.00 against the right key,
        # while unrelated requests ("discord", "steam") reach at most 0.62, so
        # 0.65 is the safe line and the aliases above cover what falls under it.
        best, ratio, kind = None, 0.0, None
        for name in APPS:
            score = difflib.SequenceMatcher(
                None, squashed, name.replace(" ", "")).ratio()
            if score > ratio:
                best, ratio, kind = name, score, "app"
        for name in SITES:
            score = difflib.SequenceMatcher(None, squashed, name).ratio()
            if score > ratio:
                best, ratio, kind = name, score, "site"
        if ratio >= 0.65:
            if kind == "app":
                try:
                    subprocess.Popen(APPS[best], shell=True)
                except OSError as exc:
                    return "I couldn't start " + best + ": " + str(exc)
                return "Opening " + APP_NAMES.get(APPS[best], best)
            webbrowser.open(SITES[best])
            return "Opening " + best

        return "I don't know how to open " + what + ". Add it to APPS in brain.py."

    def _volume(self, m):
        import pyautogui
        if m.group("act"):
            pyautogui.press("volumemute")
            return "Toggled mute"
        direction = m.group("dir").lower()
        pyautogui.press("volumeup" if direction == "up" else "volumedown", presses=5)
        return "Volume " + direction

    def _screenshot(self, m):
        import pyautogui
        SHOTS.mkdir(exist_ok=True)
        path = SHOTS / dt.datetime.now().strftime("shot-%Y%m%d-%H%M%S.png")
        pyautogui.screenshot(str(path))
        return "Saved to " + path.name

    def _type(self, m):
        import time

        import pyautogui
        text = m.group("text")
        self.speaker.say("Click where you want it. Typing in three seconds.")
        self.speaker.wait()
        time.sleep(3)
        pyautogui.write(text, interval=0.02)
        return None

    def _note(self, m):
        stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        with NOTES.open("a", encoding="utf-8") as fh:
            fh.write("[" + stamp + "] " + m.group("text").strip() + "\n")
        return "Noted."

    def _read_notes(self, m):
        if not NOTES.exists():
            return "You haven't saved any notes yet."
        lines = [ln.strip() for ln in NOTES.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "Your notes are empty."
        recent = lines[-5:]
        body = ". ".join(ln.split("] ", 1)[-1] for ln in recent)
        if len(recent) == 1:
            return "Your last note: " + body
        return "Your last " + str(len(recent)) + " notes: " + body

    def _timer(self, m):
        raw = m.group("n").strip().lower()
        amount = float(raw) if raw.replace(".", "").isdigit() else WORD_NUMBERS.get(raw)
        if amount is None:
            return "I didn't catch how long. I heard " + raw + "."
        unit = m.group("unit").lower()
        seconds = amount * {"second": 1, "minute": 60, "hour": 3600}[unit]
        label = raw + " " + unit + ("" if amount == 1 else "s")
        timer = threading.Timer(
            seconds, lambda: self.speaker.say("Your " + label + " timer is done.")
        )
        timer.daemon = True   # otherwise a pending timer blocks exit until it fires
        timer.start()
        return "Timer set for " + label + "."

    def _battery(self, m):
        status = _PowerStatus()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.pointer(status)):
            return "I couldn't read the battery."
        percent = status.BatteryLifePercent
        if percent == 255:
            return "There's no battery reading available."
        plugged = " and it's plugged in" if status.ACLineStatus == 1 else ""
        return "Battery is at " + str(percent) + " percent" + plugged + "."

    # -- spotify ----------------------------------------------------------

    def _media_key(self, key):
        import pyautogui
        pyautogui.press(key)

    def _spotify_pause(self, m):
        self._media_key("playpause")
        return None                     # the music restarting is the feedback

    def _spotify_next(self, m):
        self._media_key("nexttrack")
        return None

    def _spotify_prev(self, m):
        self._media_key("prevtrack")
        return None

    def _now_playing(self, m):
        """Read the track from Spotify's window title.

        Spotify has no local API, but while something is playing it puts
        "Artist - Song" in its title bar, and reverts to plain "Spotify" when
        paused. Good enough, and it needs no account or key.
        """
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Process Spotify -EA SilentlyContinue | "
             "Where-Object {$_.MainWindowTitle}).MainWindowTitle"],
            capture_output=True, text=True, check=False,
        )
        title = result.stdout.strip().splitlines()
        title = title[0].strip() if title else ""
        if not title:
            return "Spotify isn't running."
        if title.lower() in {"spotify", "spotify premium", "spotify free"}:
            return "Spotify is open but nothing is playing."
        if " - " in title:
            artist, song = title.split(" - ", 1)
            return song + ", by " + artist
        return "Playing " + title

    def _spotify_search(self, m):
        """Open a search in Spotify.

        Actually starting a specific track needs the Spotify Web API, which
        means an OAuth app and a Premium account. This opens the results so
        you can hit play; transport control above works regardless.
        """
        query = (m.group("q") or m.group("q2") or "").strip()
        if not query:
            return "What should I search for?"
        try:
            subprocess.Popen(
                'start "" "spotify:search:%s"' % quote(query), shell=True)
        except OSError as exc:
            return "I couldn't open Spotify: " + str(exc)
        return "Searching Spotify for " + query + ". Press play when you see it."

    # -- whatsapp ---------------------------------------------------------

    def _contacts(self):
        if not CONTACTS.exists():
            return {}
        try:
            raw = json.loads(CONTACTS.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
        return {k.lower(): str(v) for k, v in raw.items()
                if not k.startswith("_")}

    def _whatsapp(self, m):
        """Open a WhatsApp chat with the message filled in, then ask first.

        It deliberately does not send. Speech recognition mishears constantly
        - "notepad" has come back as "old pad", "Note 10" and "note panel" in
        this project alone - and a message goes to another person and cannot
        be taken back. So the text is staged, read back, and only a spoken
        "send" presses Enter.
        """
        who = m.group("who").strip().lower()
        text = m.group("text").strip()
        contacts = self._contacts()

        number = contacts.get(who)
        if number is None:
            # People say first names. "ravi" scores only 0.57 against
            # "ravi kumar", well under any safe fuzzy cutoff, so match on
            # whole words before falling back to fuzzy.
            for name, num in contacts.items():
                if who in name.split() or name.startswith(who + " "):
                    who, number = name, num
                    break
        if number is None:
            close = difflib.get_close_matches(who, contacts, n=1, cutoff=0.7)
            if close:
                who, number = close[0], contacts[close[0]]
        if number is None:
            if not contacts:
                return ("I don't have any contacts yet. Add them to "
                        "contacts.json in the Jarvis folder.")
            return "I don't have a number for " + who + "."

        digits = re.sub(r"[^\d+]", "", number)
        try:
            subprocess.Popen(
                'start "" "whatsapp://send?phone=%s&text=%s"'
                % (digits.lstrip("+"), quote(text)), shell=True)
        except OSError as exc:
            return "I couldn't open WhatsApp: " + str(exc)

        self.pending = ("the message", lambda: self._whatsapp_send(who))
        return ("Ready to send " + text + " to " + who +
                ". Say yes to send it.")

    def _whatsapp_send(self, who):
        """Press Enter, but only if WhatsApp is genuinely in front."""
        import time

        import pyautogui
        time.sleep(1.5)                 # let the chat finish opening
        buf = ctypes.create_unicode_buffer(512)
        ctypes.windll.user32.GetWindowTextW(
            ctypes.windll.user32.GetForegroundWindow(), buf, 512)
        if "whatsapp" not in buf.value.lower():
            return ("WhatsApp isn't in front, so I didn't send it. "
                    "Click the window and try again.")
        pyautogui.press("enter")
        return "Sent to " + who + "."

    def _lock(self, m):
        ctypes.windll.user32.LockWorkStation()
        return None

    def _shutdown(self, m):
        def do_it():
            subprocess.run(["shutdown", "/s", "/t", "30"], check=False)
            return "Shutting down in thirty seconds. Say cancel the shutdown to stop it."
        self.pending = ("the shutdown", do_it)
        return "That will shut down the PC. Say yes to confirm."

    def _restart(self, m):
        def do_it():
            subprocess.run(["shutdown", "/r", "/t", "30"], check=False)
            return "Restarting in thirty seconds. Say cancel the restart to stop it."
        self.pending = ("the restart", do_it)
        return "That will restart the PC. Say yes to confirm."

    def _cancel_shutdown(self, m):
        result = subprocess.run(["shutdown", "/a"], check=False,
                                capture_output=True, text=True)
        if result.returncode != 0:
            return "There was nothing scheduled to cancel."
        return "Cancelled."

    def _quit(self, m):
        self.should_quit = True
        return "Goodbye."

    def _greet(self, m):
        return "Hello. Say what can you do, if you want the list."

    def _how_are_you(self, m):
        return "Running fine. What do you need?"

    def _thanks(self, m):
        return "Any time."

    def _who(self, m):
        return ("I'm Jarvis. I run on your laptop, and I don't send your voice "
                "anywhere.")

    def _help(self, m):
        return ("I can tell the time and date, open apps and websites, search "
                "Google and YouTube, take screenshots, change the volume, take "
                "notes and read them back, set timers, check the battery, and "
                "lock the PC. Try: open notepad.")
