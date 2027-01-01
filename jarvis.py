"""Jarvis - an offline-first voice assistant for Windows.

    python jarvis.py            push to talk: ENTER, speak, ENTER
    python jarvis.py --listen   always listening, wake word required
    python jarvis.py --always   always listening, no wake word
    python jarvis.py --text     type commands instead of speaking them
    python jarvis.py --meter    measure mic levels, then exit
    python jarvis.py --devices  list microphones and voices, then exit

Speech recognition and speech synthesis both run locally.  Only the Claude
fallback (for questions with no matching command) needs the internet.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
import time
from pathlib import Path

# Whisper invents these out of silence and room noise. Acting on them means
# Jarvis talks to itself, so they are dropped before dispatch.
HALLUCINATIONS = {
    "you", "thank you", "thanks for watching", "thank you.", "bye", "so",
    "god bless", "the", "uh", "um", "mm", "hmm", "yeah", "okay", "ok",
    ".", "!", "?", "...",
}

BASE = Path(__file__).resolve().parent
CONFIG_PATH = BASE / "config.json"

DEFAULTS = {
    "wake_word": "jarvis",
    "always_listening": False,
    "follow_up_seconds": 20,
    "whisper_model": "base.en",
    "language": "en",
    "voice": "Zira",
    "speech_rate": 185,
    "use_claude": True,
    "claude_model": "claude-opus-5",
    "mic_device": None,
    "threshold": None,       # set a number here to skip auto-calibration
}


def load_config():
    config = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        config.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    return config


def strip_wake_word(text, wake_word, cutoff=0.45):
    """Return the command after the wake word, or None if it wasn't said.

    An empty string means the wake word was said on its own ("Jarvis?").

    A clean match is tried first.  Failing that the opening word is compared
    fuzzily, because Whisper mangles a name it has no context for - "Jarvis"
    has come back as "Dharas", "Jervis" and "Travis" in real use, and every
    one of those silently threw the command away.  Measured on this mic, the
    real mishears score 0.50-0.83 against "jarvis" while the highest-scoring
    genuine command word ("first") reaches only 0.36, so 0.45 separates them.

    Returns (command, exact).  `exact` is False for a fuzzy hit, and the
    caller uses that to stay silent rather than answering noise out loud.
    """
    lowered = text.lower()
    index = lowered.find(wake_word.lower())
    if index != -1:
        return text[index + len(wake_word):].strip(" ,.?!"), True

    words = text.split()
    if words:
        first = words[0].lower().strip(",.?!")
        if difflib.SequenceMatcher(None, first, wake_word.lower()).ratio() >= cutoff:
            return " ".join(words[1:]).strip(" ,.?!"), False
    return None, False


def load_api_key():
    """Find the key in the environment, else in api_key.txt beside this file.

    The file exists so the key can be set without a terminal and without
    restarting anything. It is listed in .gitignore - keep it out of any
    repo or shared folder.
    """
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key and key.strip():
        return key.strip()
    path = BASE / "api_key.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                os.environ["ANTHROPIC_API_KEY"] = line
                return line
    return None


def attach_ai(brain, config):
    """Give brain its Claude fallback, if a key is available.

    Built after the Brain rather than passed into it: the Agent's tools call
    back into the same Brain, so the two reference each other.
    """
    if not config["use_claude"]:
        return False
    if not load_api_key():
        print("  (no API key - built-in commands only. See README to add one.)")
        return False
    from agent import Agent
    brain.claude = Agent(brain, model=config["claude_model"])
    return True


def run_meter(config, seconds=15):
    """Measure mic levels so the threshold can be set from data, not a guess.

    Deliberately phase-free: talk whenever you like during the recording.
    Most of a session is silence between words, so the low percentile is the
    noise floor and the high percentile is speech - no need to coordinate
    "be quiet now" / "talk now" with whoever is running this.

    Whisper is not loaded; this only exercises the capture path.
    """
    import numpy as np
    from ears import Ears, _rms

    ears = Ears(device=config["mic_device"], load_model=False)
    ears.start()
    print("Recording for %d seconds - talk normally at any point.\n" % seconds)

    levels = []
    blocks = int(seconds * 16000 / 1024)
    for i in range(blocks):
        level = _rms(ears.q.get())
        levels.append(level)
        if i % 4 == 0:
            print("  %4.1fs  %.4f %s"
                  % (i * 1024 / 16000, level, "#" * min(60, int(level * 400))))
    ears.close()

    arr = np.array(levels)
    floor = float(np.percentile(arr, 20))
    speech = float(np.percentile(arr, 90))
    peak = float(arr.max())
    print("\n  noise floor (20th pct) : %.4f" % floor)
    print("  speech      (90th pct) : %.4f" % speech)
    print("  loudest block          : %.4f" % peak)

    if speech <= floor * 1.6:
        print("\n  Nothing here rises above the noise. Either no one spoke, or the")
        print("  wrong mic is selected - check `--devices` and Windows mute.")
        return 1

    # Sit between the two, nearer the floor so quiet words still register.
    suggested = floor + (speech - floor) * 0.35
    print("\n  Suggested threshold: %.4f" % suggested)
    print('  In config.json:  "threshold": %.4f' % suggested)
    return 0


def run_push_to_talk(config):
    """Record only while you ask it to. ENTER starts, ENTER stops.

    This is the default because the always-listening mode could not be made
    reliable on this hardware: a threshold high enough to reject the mic
    array's noise also rejected quiet speech, and a low one fed Whisper room
    noise, which it answers by inventing fluent sentences. Recording on demand
    removes the entire problem - no threshold, no VAD, and no wake word to
    mishear, because everything captured is meant for Jarvis.
    """
    import queue as queue_mod
    import threading

    import numpy as np
    from brain import Brain
    from ears import Ears
    from speaker import Speaker

    speaker = Speaker(rate=config["speech_rate"], voice_hint=config["voice"])
    brain = Brain(speaker)
    attach_ai(brain, config)

    print("Loading the speech model...")
    ears = Ears(
        model_size=config["whisper_model"],
        language=config["language"],
        device=config["mic_device"],
    )
    ears.start()
    print("\nReady. Press ENTER, speak, then press ENTER again.")
    print("Type 'q' then ENTER to quit. No wake word needed.\n")

    try:
        while not brain.should_quit:
            if input("[ENTER to record] ").strip().lower() in {"q", "quit", "exit"}:
                break

            ears.flush()
            frames: list = []
            stop = threading.Event()

            def collect():
                while not stop.is_set():
                    try:
                        frames.append(ears.q.get(timeout=0.1))
                    except queue_mod.Empty:
                        pass

            worker = threading.Thread(target=collect, daemon=True)
            worker.start()
            input("  recording... [ENTER to stop] ")
            stop.set()
            worker.join()

            if not frames:
                print("  nothing captured\n")
                continue
            audio = np.concatenate(frames)
            print("  %.1fs captured, transcribing..." % (len(audio) / 16000))
            heard = ears.transcribe(audio, strict=False)
            if not heard:
                print("  couldn't make out any speech\n")
                continue
            print("  heard: " + heard)
            speaker.say(brain.handle(heard))
            speaker.wait()
            print()
    except (EOFError, KeyboardInterrupt):
        print("\nStopping.")
    finally:
        ears.close()
        speaker.shutdown()


def run_text_mode(config):
    """Same brain, keyboard instead of a microphone. Useful before the mic works."""
    from brain import Brain
    from speaker import Speaker

    speaker = Speaker(rate=config["speech_rate"], voice_hint=config["voice"])
    brain = Brain(speaker)
    attach_ai(brain, config)
    print("Text mode. Type a command, or 'exit' to quit.\n")
    while not brain.should_quit:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        speaker.say(brain.handle(text))
        speaker.wait()
    speaker.shutdown()


def run_voice_mode(config, always_listening):
    from brain import Brain
    from ears import Ears
    from speaker import Speaker

    speaker = Speaker(rate=config["speech_rate"], voice_hint=config["voice"])
    brain = Brain(speaker)
    attach_ai(brain, config)

    print("Loading the speech model (first run downloads it)...")
    ears = Ears(
        model_size=config["whisper_model"],
        language=config["language"],
        device=config["mic_device"],
        is_muted=speaker.is_busy,
    )
    ears.start()
    print("Letting the mic gain settle...")
    if config["threshold"]:
        floor = ears.calibrate()
        ears.threshold = float(config["threshold"])
        print("  noise floor %.4f, threshold %.4f (pinned in config.json)"
              % (floor, ears.threshold))
    else:
        floor = ears.calibrate()
        print("  noise floor %.4f, speech threshold %.4f" % (floor, ears.threshold))

    wake_word = config["wake_word"]
    if always_listening:
        print("Listening to everything. Say 'goodbye' to stop.\n")
    else:
        print("Ready. Say '%s' followed by a command. Ctrl+C to stop.\n" % wake_word)
    speaker.say("Jarvis online.")
    speaker.wait()
    ears.flush()

    awake_until = 0.0
    try:
        while not brain.should_quit:
            audio = ears.next_utterance()
            heard = ears.transcribe(audio)
            if not heard:
                continue
            if heard.lower().strip(" .,!?") in HALLUCINATIONS:
                print("  (ignored noise: %s)" % heard)
                continue
            print("  heard: " + heard)

            if always_listening or time.time() < awake_until:
                command, exact = heard, True
            else:
                command, exact = strip_wake_word(heard, wake_word)
                if command is None:
                    continue          # not addressed to Jarvis
                if not command:
                    speaker.say("Yes?")
                    speaker.wait()
                    ears.flush()
                    awake_until = time.time() + config["follow_up_seconds"]
                    continue

            # On a fuzzy wake-word hit, only speak if a command actually
            # matched. Otherwise Jarvis answers its own hallucinations aloud.
            reply = brain.handle(command, quiet_if_unknown=not exact)
            if reply is None and not exact:
                continue
            speaker.say(reply)
            speaker.wait()
            ears.flush()
            awake_until = time.time() + config["follow_up_seconds"]
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        ears.close()
        speaker.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Jarvis voice assistant")
    parser.add_argument("--listen", action="store_true",
                        help="always-listening wake word mode (noisy on this mic)")
    parser.add_argument("--always", action="store_true",
                        help="with --listen, skip the wake word entirely")
    parser.add_argument("--text", action="store_true",
                        help="type commands instead of speaking them")
    parser.add_argument("--devices", action="store_true",
                        help="list microphones and voices, then exit")
    parser.add_argument("--meter", action="store_true",
                        help="measure mic levels and suggest a threshold")
    args = parser.parse_args()

    config = load_config()

    if args.devices:
        import ears
        import speaker
        print(ears.list_devices())
        print("\nVoices: " + ", ".join(speaker.list_voices()))
        return 0

    if args.meter:
        return run_meter(config)

    if args.text:
        run_text_mode(config)
    elif args.listen or args.always:
        run_voice_mode(config, args.always or config["always_listening"])
    else:
        run_push_to_talk(config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
