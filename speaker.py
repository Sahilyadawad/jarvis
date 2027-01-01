"""Text-to-speech for Jarvis, using the Windows SAPI5 voices via pyttsx3.

All speech goes through one worker thread.  SAPI's COM objects are bound to
the thread that created them, so the engine is built inside that thread and
never touched from anywhere else - which also lets a background timer call
say() safely.
"""

from __future__ import annotations

import queue
import threading

import pyttsx3


class Speaker:
    def __init__(self, rate=185, voice_hint=None, volume=1.0):
        self.rate = rate
        self.voice_hint = voice_hint
        self.volume = volume
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _make_engine(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        if self.voice_hint:
            for v in engine.getProperty("voices"):
                if self.voice_hint.lower() in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
        return engine

    def _run(self):
        engine = self._make_engine()
        while True:
            if self._queue.empty():
                self._idle.set()
            text = self._queue.get()
            if text is None:
                return
            self._idle.clear()
            print(f"  JARVIS: {text}")
            try:
                engine.say(text)
                engine.runAndWait()
            except RuntimeError:
                # SAPI's run loop occasionally wedges; a fresh engine clears it.
                engine = self._make_engine()
                engine.say(text)
                engine.runAndWait()

    def say(self, text: str | None):
        """Queue a line. Safe to call from any thread; returns immediately."""
        if text:
            self._idle.clear()
            self._queue.put(text)

    def is_busy(self) -> bool:
        return not self._idle.is_set()

    def wait(self):
        """Block until everything queued has been spoken."""
        self._idle.wait()

    def shutdown(self):
        self._queue.put(None)


def list_voices() -> list[str]:
    engine = pyttsx3.init()
    return [v.name for v in engine.getProperty("voices")]
