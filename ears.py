"""Microphone capture and speech-to-text for Jarvis.

Audio arrives in 64 ms blocks.  An energy gate decides where an utterance
starts and stops, and faster-whisper (int8 on the CPU) turns it into text.
"""

from __future__ import annotations

import queue
import re
from collections import deque

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024
BLOCKS_PER_SEC = SAMPLE_RATE / BLOCK_SIZE


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(block))))


class Ears:
    def __init__(self, model_size="base.en", language="en", device=None,
                 silence_sec=0.8, min_speech_sec=0.35, max_utterance_sec=15.0,
                 is_muted=None, load_model=True):
        self.model = None
        if load_model:
            # Imported here because loading the model takes a few seconds and
            # we want the "loading" message on screen before it happens.
            from faster_whisper import WhisperModel
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.language = language
        self.threshold = 0.02
        self.silence_blocks = int(silence_sec * BLOCKS_PER_SEC)
        self.min_speech_blocks = int(min_speech_sec * BLOCKS_PER_SEC)
        self.max_blocks = int(max_utterance_sec * BLOCKS_PER_SEC)
        self.is_muted = is_muted or (lambda: False)
        # The gate only opens once audio is already loud, so by then the first
        # syllable is gone - which is fatal for the wake word ("Jarvis" came
        # back as "The other way is"). Keep the blocks just before the trigger
        # and prepend them.
        self.pre_roll: deque[np.ndarray] = deque(maxlen=int(0.4 * BLOCKS_PER_SEC))
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK_SIZE,
            dtype="float32", device=device, callback=self._on_audio,
        )

    def _on_audio(self, indata, frames, time_info, status):
        self.q.put(indata[:, 0].copy())

    def start(self):
        self.stream.start()

    def close(self):
        self.stream.stop()
        self.stream.close()

    def flush(self):
        """Throw away anything captured while Jarvis was talking."""
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def calibrate(self, seconds=1.5, warmup_sec=3.0) -> float:
        """Set the speech threshold from the current room noise.

        The first seconds after the stream opens are thrown away.  This mic
        array's automatic gain reads ~10x hotter than the room while it
        settles (measured: 0.04-0.076 for the first 4.4s, then 0.0025), and
        calibrating inside that window puts the threshold above normal
        speech - which makes Jarvis deaf to everything.
        """
        for _ in range(int(warmup_sec * BLOCKS_PER_SEC)):
            self.q.get()
        self.flush()
        levels = [_rms(self.q.get()) for _ in range(int(seconds * BLOCKS_PER_SEC))]
        floor = float(np.median(levels))
        # A few false triggers are cheap (the wake word filters them out);
        # missing every word is not. So the cap stays well under speech level.
        self.threshold = min(max(0.010, floor * 3.0), 0.03)
        return floor

    def next_utterance(self) -> np.ndarray:
        """Block until someone speaks, then return the audio once they stop."""
        buf: list[np.ndarray] = []
        silent = spoken = 0
        while True:
            block = self.q.get()
            if self.is_muted():          # Jarvis is talking - don't hear ourselves
                buf, silent, spoken = [], 0, 0
                self.pre_roll.clear()
                continue
            if _rms(block) > self.threshold:
                if not buf:
                    buf.extend(self.pre_roll)    # recover the clipped onset
                buf.append(block)
                spoken += 1
                silent = 0
            elif buf:
                buf.append(block)        # keep the tail so words aren't clipped
                silent += 1
                if silent >= self.silence_blocks:
                    if spoken >= self.min_speech_blocks:
                        return np.concatenate(buf)
                    buf, silent, spoken = [], 0, 0   # too short, was probably a cough
            else:
                self.pre_roll.append(block)
            if len(buf) >= self.max_blocks:
                return np.concatenate(buf)

    def transcribe(self, audio: np.ndarray, strict: bool = True) -> str:
        """Transcribe an utterance, returning "" when it was not really speech.

        Whisper does not stay quiet when handed noise - it invents fluent
        English ("and we'll see you in the next video", "Okay. Okay. Okay.").
        Three guards, because the energy gate alone will always let some room
        noise through:

        condition_on_previous_text=False   stops the repetition spiral, where
            one hallucinated line becomes the prompt for the next
        temperature=0                      no sampling fallback, which is
            where the fluent inventions come from
        per-segment confidence             drop segments Whisper itself is
            unsure about
        """
        if len(audio) < 0.5 * SAMPLE_RATE:      # too short to be a command
            return ""
        segments, _ = self.model.transcribe(
            audio, language=self.language, beam_size=1, vad_filter=True,
            condition_on_previous_text=False, temperature=0,
            no_speech_threshold=0.6,
        )
        # In push-to-talk we know a human deliberately spoke, so the confidence
        # filters only throw away good audio. They matter when a noise-triggered
        # gate is deciding what was speech in the first place.
        if strict:
            kept = [s.text.strip() for s in segments
                    if s.no_speech_prob < 0.6 and s.avg_logprob > -1.0]
        else:
            kept = [s.text.strip() for s in segments]
        return _collapse_repeats(" ".join(kept).strip())


def _collapse_repeats(text: str, limit: int = 2) -> str:
    """Squash Whisper's stutter loops ("please, please, please" x100).

    It repeats within a single segment, so decoder settings can't prevent it -
    it has to be cleaned up after the fact.
    """
    def dedup(parts):
        out: list[str] = []
        for part in parts:
            key = part.lower().strip(" ,.!?")
            if len(out) >= limit and all(
                p.lower().strip(" ,.!?") == key for p in out[-limit:]
            ):
                continue
            out.append(part)
        return out

    text = " ".join(dedup(text.split()))                    # "please please please"
    return " ".join(dedup(re.split(r"(?<=[.!?])\s+", text)))  # whole sentences


def list_devices():
    return sd.query_devices()
