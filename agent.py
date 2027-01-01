"""Claude with tools - the "say it however you like" layer.

brain.py matches fixed phrasings. It is instant and free, so it stays the
fast path. This handles everything it misses: Claude reads the request in
whatever words you used, picks actions itself, and can chain several in one
go ("take a screenshot and then lock the pc").

The tools are the same whitelist brain.py exposes. Claude choosing between
them does not widen what Jarvis can do to the machine - it widens how you
are allowed to ask.
"""

from __future__ import annotations

import anthropic
from anthropic import beta_tool

SYSTEM = (
    "You are Jarvis, a voice assistant on the user's Windows laptop. Your "
    "reply is read aloud by a text-to-speech engine.\n\n"
    "Rules:\n"
    "- Use a tool whenever the user is asking you to DO something. Do not "
    "describe what you would do - do it.\n"
    "- Answer questions directly from your own knowledge; no tool needed.\n"
    "- Keep every reply to one or two short spoken sentences. No markdown, "
    "no bullet points, no code blocks, no emoji - it is all read out loud.\n"
    "- Speech recognition makes mistakes. If a request is garbled, say what "
    "you think was meant and ask, rather than guessing at an action.\n"
    "- You cannot run arbitrary commands, delete files, or install anything. "
    "If asked, say plainly that you can't.\n"
    "- send_whatsapp only STAGES a message for the user to confirm out loud. "
    "Say what you staged and that they need to say yes. Never tell them a "
    "message has been sent."
)


class Agent:
    """Claude, wired to the actions in brain.py."""

    def __init__(self, brain, model="claude-opus-5", max_turns=12):
        self.brain = brain
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_turns = max_turns
        self.history: list = []
        self.tools = self._build_tools()

    # -- tools ------------------------------------------------------------

    def _build_tools(self):
        brain = self.brain

        def run(phrase):
            """Dispatch through brain's own rules, reusing its alias and fuzzy
            matching. quiet_if_unknown stops it recursing back into Claude."""
            return brain.handle(phrase, quiet_if_unknown=True) or "That didn't work."

        @beta_tool
        def open_app(name: str) -> str:
            """Open an application or website on the user's Windows PC.

            Args:
                name: What to open, e.g. "notepad", "chrome", "youtube",
                    "task manager", "github.com".
            """
            return run("open " + name)

        @beta_tool
        def search_web(query: str) -> str:
            """Search Google in the user's browser.

            Args:
                query: What to search for.
            """
            return run("search for " + query)

        @beta_tool
        def search_youtube(query: str) -> str:
            """Search YouTube in the user's browser.

            Args:
                query: What to look for on YouTube.
            """
            return run("play " + query + " on youtube")

        @beta_tool
        def get_time() -> str:
            """Get the current local time."""
            return run("what time is it")

        @beta_tool
        def get_date() -> str:
            """Get today's date."""
            return run("what is the date")

        @beta_tool
        def battery_status() -> str:
            """Check the laptop battery percentage and whether it is charging."""
            return run("what is the battery")

        @beta_tool
        def set_volume(direction: str) -> str:
            """Change the system volume.

            Args:
                direction: One of "up", "down", or "mute".
            """
            if direction.lower() == "mute":
                return run("mute")
            return run("volume " + direction.lower())

        @beta_tool
        def take_screenshot() -> str:
            """Capture the screen and save it to the screenshots folder."""
            return run("take a screenshot")

        @beta_tool
        def save_note(text: str) -> str:
            """Save a note for the user to read back later.

            Args:
                text: The note to remember.
            """
            return run("remember that " + text)

        @beta_tool
        def read_notes() -> str:
            """Read back the user's most recent saved notes."""
            return run("read my notes")

        @beta_tool
        def set_timer(amount: int, unit: str) -> str:
            """Set a timer that speaks aloud when it finishes.

            Args:
                amount: How many units to wait.
                unit: One of "second", "minute", or "hour".
            """
            return run("set a timer for %d %ss" % (amount, unit.rstrip("s")))

        @beta_tool
        def type_text(text: str) -> str:
            """Type text into whatever window the user clicks on next.

            Args:
                text: The text to type out.
            """
            return run("type " + text)

        @beta_tool
        def lock_pc() -> str:
            """Lock the Windows screen."""
            return run("lock the computer")

        @beta_tool
        def spotify_control(action: str) -> str:
            """Control Spotify playback. Works even if Spotify isn't focused.

            Args:
                action: One of "pause" (also resumes - it toggles), "next",
                    or "previous".
            """
            action = action.lower().strip()
            if action in {"next", "skip", "forward"}:
                return run("next song") or "Skipped."
            if action in {"previous", "prev", "back"}:
                return run("previous song") or "Went back."
            return run("pause the music") or "Toggled playback."

        @beta_tool
        def spotify_search(query: str) -> str:
            """Open a search in the Spotify app so the user can press play.

            Starting a specific track outright needs the Spotify Web API,
            which this does not use, so this stops at the results.

            Args:
                query: Song, artist or album to look for.
            """
            return run("play " + query + " on spotify")

        @beta_tool
        def now_playing() -> str:
            """Report what Spotify is currently playing, if anything."""
            return run("what's playing")

        @beta_tool
        def send_whatsapp(contact: str, message: str) -> str:
            """Stage a WhatsApp message - it does NOT send.

            Opens the chat with the text filled in and asks the user to
            confirm out loud. Tell the user what you staged and that they
            need to say yes. Never claim the message has been sent.

            Args:
                contact: Name from the user's contacts, e.g. "mom".
                message: The message text.
            """
            return run("message " + contact + " saying " + message)

        return [
            open_app, search_web, search_youtube, get_time, get_date,
            battery_status, set_volume, take_screenshot, save_note,
            read_notes, set_timer, type_text, lock_pc,
            spotify_control, spotify_search, now_playing, send_whatsapp,
        ]

    # -- conversation -----------------------------------------------------

    def ask(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        self._trim()
        try:
            runner = self.client.beta.messages.tool_runner(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM,
                tools=self.tools,
                messages=self.history,
            )
            last = None
            for message in runner:
                last = message
                self.history.append({"role": "assistant", "content": message.content})
                response = runner.generate_tool_call_response()
                if response is not None:
                    self.history.append(response)
        except anthropic.RateLimitError:
            return self._failed("I'm being rate limited. Try again in a moment.")
        except anthropic.APIConnectionError:
            return self._failed("I can't reach the internet right now.")
        except anthropic.AuthenticationError:
            return self._failed("My API key isn't valid.")
        except anthropic.APIStatusError as exc:
            return self._failed("The API returned error %s." % exc.status_code)

        if last is None:
            return self._failed("I didn't get an answer.")
        if last.stop_reason == "refusal":
            return self._failed("I can't help with that one.")

        reply = " ".join(b.text for b in last.content if b.type == "text").strip()
        return reply or "Done."

    def _failed(self, message):
        """Drop the turn so a failure doesn't poison the next request."""
        while self.history and self.history[-1]["role"] != "user":
            self.history.pop()
        if self.history:
            self.history.pop()
        return message

    def _trim(self):
        """Keep recent turns only, never starting the window mid-exchange."""
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]
        while self.history and self.history[0]["role"] != "user":
            self.history.pop(0)
