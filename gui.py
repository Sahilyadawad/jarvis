"""Jarvis as a desktop window - click the button, talk, click again.

A window rather than a terminal app on purpose: push-to-talk needs a real
keypress, and a console launched by another program has no keyboard attached
to it.  A button always does.

Tk is single-threaded and its widgets must only be touched from the main
thread, so the model load, the audio capture and the transcription all run on
workers that post events onto a queue.  The UI drains that queue on a timer.
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import scrolledtext

import numpy as np

BG = "#12141a"
PANEL = "#1b1f27"
FG = "#e6e9ef"
MUTED = "#8b93a7"
ACCENT = "#4da3ff"
LIVE = "#ff5f56"
OK = "#4ade80"


class JarvisApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.ears = None
        self.brain = None
        self.speaker = None
        self.ready = False
        self.recording = False
        self.frames: list[np.ndarray] = []
        self.stop_capture = threading.Event()

        root.title("Jarvis")
        root.configure(bg=BG)
        root.geometry("520x460")
        root.minsize(420, 380)

        tk.Label(root, text="JARVIS", bg=BG, fg=FG,
                 font=("Segoe UI", 20, "bold")).pack(pady=(18, 0))
        self.status = tk.Label(root, text="Loading the speech model...",
                               bg=BG, fg=MUTED, font=("Segoe UI", 10))
        self.status.pack(pady=(4, 14))

        self.button = tk.Button(
            root, text="Loading...", command=self.toggle, state="disabled",
            bg=PANEL, fg=MUTED, activebackground=ACCENT, activeforeground="#000",
            font=("Segoe UI", 13, "bold"), relief="flat", bd=0,
            width=22, height=2, cursor="hand2",
        )
        self.button.pack(pady=(0, 16))

        self.log = scrolledtext.ScrolledText(
            root, bg=PANEL, fg=FG, font=("Consolas", 10), relief="flat", bd=0,
            wrap="word", insertbackground=FG, height=10,
        )
        self.log.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.log.configure(state="disabled")
        self.log.tag_config("you", foreground=ACCENT)
        self.log.tag_config("jarvis", foreground=OK)
        self.log.tag_config("muted", foreground=MUTED)

        self.write("Starting up. The first load takes a few seconds.\n", "muted")
        threading.Thread(target=self._load, daemon=True).start()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(50, self._drain)

    # -- plumbing ---------------------------------------------------------

    def write(self, text, tag="muted"):
        self.log.configure(state="normal")
        self.log.insert("end", text, tag)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _load(self):
        try:
            from brain import Brain
            from ears import Ears
            from jarvis import attach_ai, load_config
            from speaker import Speaker

            config = load_config()
            self.speaker = Speaker(rate=config["speech_rate"],
                                   voice_hint=config["voice"])
            self.brain = Brain(self.speaker)
            attach_ai(self.brain, config)
            self.ears = Ears(model_size=config["whisper_model"],
                             language=config["language"],
                             device=config["mic_device"])
            self.ears.start()
            self.events.put(("ready", None))
        except Exception as exc:                     # surface it in the window
            self.events.put(("fatal", "%s: %s" % (type(exc).__name__, exc)))

    def _drain(self):
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "ready":
                self.ready = True
                self.status.configure(text="Click, speak, then click again")
                self.button.configure(text="Click to talk", state="normal",
                                      bg=ACCENT, fg="#08111f")
                self.write("Ready. No wake word needed.\n\n", "muted")
            elif kind == "fatal":
                self.status.configure(text="Failed to start")
                self.write("\nERROR: %s\n" % payload, "you")
            elif kind == "heard":
                self.write("you:    %s\n" % payload, "you")
            elif kind == "reply":
                self.write("jarvis: %s\n\n" % payload, "jarvis")
            elif kind == "note":
                self.write("%s\n" % payload, "muted")
            elif kind == "idle":
                self.status.configure(text="Click, speak, then click again")
                self.button.configure(text="Click to talk", state="normal",
                                      bg=ACCENT, fg="#08111f")
            elif kind == "quit":
                self.close()
                return
        self.root.after(50, self._drain)

    # -- recording --------------------------------------------------------

    def toggle(self):
        if not self.ready:
            return
        if not self.recording:
            self.recording = True
            self.frames = []
            self.stop_capture.clear()
            self.ears.flush()
            self.status.configure(text="Listening...")
            self.button.configure(text="Stop and send", bg=LIVE, fg="#fff")
            threading.Thread(target=self._capture, daemon=True).start()
        else:
            self.recording = False
            self.stop_capture.set()
            self.status.configure(text="Thinking...")
            self.button.configure(text="Working...", state="disabled",
                                  bg=PANEL, fg=MUTED)

    def _capture(self):
        while not self.stop_capture.is_set():
            try:
                self.frames.append(self.ears.q.get(timeout=0.1))
            except queue.Empty:
                pass
        self._process()

    def _process(self):
        if not self.frames:
            self.events.put(("note", "Nothing was captured."))
            self.events.put(("idle", None))
            return
        audio = np.concatenate(self.frames)
        seconds = len(audio) / 16000
        if seconds < 0.5:
            self.events.put(("note", "Too short - hold it a little longer."))
            self.events.put(("idle", None))
            return
        heard = self.ears.transcribe(audio, strict=False)
        if not heard:
            self.events.put(("note", "Couldn't make out any speech."))
            self.events.put(("idle", None))
            return
        self.events.put(("heard", heard))
        try:
            reply = self.brain.handle(heard)
        except Exception as exc:
            reply = "That command failed: %s" % exc
        if reply:
            self.events.put(("reply", reply))
            self.speaker.say(reply)
        if self.brain.should_quit:
            self.speaker.wait()
            self.events.put(("quit", None))
            return
        self.events.put(("idle", None))

    def close(self):
        try:
            self.stop_capture.set()
            if self.ears:
                self.ears.close()
            if self.speaker:
                self.speaker.shutdown()
        finally:
            self.root.destroy()


def main():
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    root = tk.Tk()
    JarvisApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
