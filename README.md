# Jarvis

A voice assistant for Windows. Speech recognition and speech run **locally** —
only the Claude fallback (for questions with no matching command) needs internet.

```
jarvis.py    main loop: listen -> transcribe -> dispatch -> speak
ears.py      mic capture, energy-based VAD, faster-whisper transcription
speaker.py   text-to-speech on one worker thread (Windows SAPI5 voices)
brain.py     the command rules and their handlers
llm.py       Claude fallback for anything the rules don't cover
config.json  wake word, model size, voice, rate
```

## Using it

**Double-click `Jarvis` on your Desktop.** A window opens: click **Click to
talk**, speak, click **Stop and send**. No wake word, no terminal.

Say "what can you do" to hear the list.

### Why a button instead of always listening

The always-listening mode could not be made reliable on this laptop's mic
array, and the reason is worth recording. A threshold high enough to reject
its noise floor also rejected quiet speech; a low one fed Whisper room noise,
which it answers by inventing fluent sentences ("and we'll see you in the next
video", "Okay. Okay. Okay." x20). Both failure modes are in the git-less
history of this file's tuning table.

Recording on demand deletes that whole class of bug. Nothing has to guess
where speech starts or stops, so there is no threshold, no voice-activity
detection, and no wake word to be misheard as "Dharas".

The old mode is still there — `python jarvis.py --listen` — if you want it.

## Setup

**1. Install the dependencies** (~350 MB, 3–6 minutes — ctranslate2 and
onnxruntime are the big ones):

```bash
pip install -r C:\Users\Hp\jarvis\requirements.txt
```

**2. Try it without a microphone first.** Text mode uses the exact same brain,
so you can confirm the commands work before debugging audio:

```bash
python C:\Users\Hp\jarvis\jarvis.py --text
```

Type `what time is it`, `open notepad`, `set a timer for 1 minute`, `goodbye`.

**3. Check your microphone and voices:**

```bash
python C:\Users\Hp\jarvis\jarvis.py --devices
```

If the default input isn't the mic you want, put its number in `config.json` as
`"mic_device": 3`. If `Zira` isn't listed, set `"voice"` to one that is.

**4. Run it.** The first run downloads the Whisper model (~150 MB, one time):

```bash
python C:\Users\Hp\jarvis\jarvis.py
```

It calibrates to your room noise for 1.5 seconds, says "Jarvis online", then
waits for the wake word. Say **"Jarvis, what time is it"**. After it answers you
get 20 seconds where the wake word is optional, so follow-ups feel natural.

`--always` drops the wake word entirely. `Ctrl+C` or "goodbye" stops it.

## Adding your API key

Without a key, anything the rules don't match gets "I don't have a command
for that." With one, Claude answers it *and* can run the actions itself.

Open `api_key.txt` in this folder, replace everything in it with your key
(starts with `sk-ant-`, from https://console.anthropic.com/settings/keys),
save, then close and reopen Jarvis. That's it — no terminal, no reboot.

`api_key.txt` is in `.gitignore`. Anyone holding that key can spend on your
account, so don't commit it or put the folder in a shared drive.

Alternatively, set it as an environment variable — that takes precedence:

```bash
setx ANTHROPIC_API_KEY "sk-ant-..."
```

`setx` only affects **new** terminals, not the one you run it in.

### What the key unlocks

`brain.py`'s rules stay the fast path: instant, free, and offline. Anything
they miss goes to `agent.py`, where Claude gets the same actions as tools and
picks them itself. So phrasing stops mattering:

| without a key | with a key |
|---|---|
| "open notepad" only in known phrasings | "could you get notepad up for me" |
| "set a timer for 5 minutes" | "remind me in five" |
| "who invented the telephone" → refused | answered |
| one action per sentence | "screenshot it and then lock the pc" |

It is **not** a shell. Claude picks from the same 13 whitelisted actions —
no arbitrary commands, no installing, no deleting files. The key widens how
you can ask, not what Jarvis is allowed to do.

Replies are capped at 1024 tokens and the system prompt asks for one or two
spoken sentences, because you are waiting on them out loud.

## Commands it knows

| Say | It does |
|---|---|
| what time is it / what's the date | tells you |
| open notepad / chrome / vs code / youtube / github.com | launches it |
| search for X · google X | Google in your browser |
| play X on youtube · search youtube for X | YouTube results |
| volume up / down / mute | media keys |
| take a screenshot | saves to `screenshots/` |
| type X | clicks-and-waits 3s, then types X |
| remember that X | appends to `notes.txt` |
| read my notes | reads the last 5 back |
| set a timer for 10 minutes | speaks when it's up |
| what's the battery | percent + charging |
| lock the computer | locks the screen |
| shutdown / restart the pc | **asks first**, then 30s delay |
| cancel the shutdown | aborts it |
| goodbye | exits |
| pause / next song / previous song | Spotify transport |
| what's playing | reads Spotify's window title |
| play lofi beats on spotify | opens the search — see below |
| message mom saying I'll be late | **stages** a WhatsApp — see below |

## Spotify

Transport control (pause, next, previous) uses Windows media keys, so it
works whether or not Spotify has focus, and needs no account or key.

"what's playing" reads Spotify's title bar, which shows `Artist - Song` while
playing. There is no local API to ask properly.

`play X on spotify` opens the **search results** and stops there. Actually
starting a specific track requires the Spotify Web API — an OAuth app plus a
Premium account. Say the word if you want that wired up.

## WhatsApp

Put your contacts in `contacts.json` — the key is what you *say*, the value is
the number with country code:

```json
{ "mom": "+919876543210", "ravi kumar": "+919812345678" }
```

First names work: "message ravi saying call me back" finds "ravi kumar".

**It stages the message; it does not send it.** The chat opens with the text
filled in, Jarvis reads it back, and only a spoken "yes" presses Enter. Before
pressing, it checks WhatsApp is actually the foreground window and refuses if
it isn't.

That is deliberate. Speech recognition mishears constantly — "notepad" has
come back as "old pad", "Note 10" and "note panel" in this project alone — and
a message goes to another person and cannot be recalled. Opening a wrong app
costs a click; sending a wrong message to your mother does not.

`contacts.json` holds personal phone numbers and is in `.gitignore`.

Anything else → Claude (if configured).

## Adding your own command

Two lines in `brain.py`. Add a rule to the list in `__init__`:

```python
(r"\bopen my project\b", self._project),
```

and the handler — whatever it returns is spoken:

```python
def _project(self, m):
    subprocess.Popen(r"code C:\Users\Hp\smart-sugarcane-ai", shell=True)
    return "Opening the sugarcane project"
```

Rules are tested in order, so put specific ones above general ones. New apps
can just go in the `APPS` dict, new websites in `SITES`.

## Tuning

| Symptom | Fix |
|---|---|
| Too slow to respond | `"whisper_model": "tiny.en"` — ~2x faster, less accurate |
| Misses words / poor accuracy | `"whisper_model": "small.en"` — slower but much better |
| Cuts you off mid-sentence | raise `silence_sec` in `ears.py` (default 0.8) |
| Triggers on background noise | raise the `3.0` multiplier in `Ears.calibrate` |
| Doesn't hear you at all | lower the `0.012` floor in `Ears.calibrate`, or set `mic_device` |
| Voice too fast/slow | `"speech_rate"` (default 185) |

### Measured on this machine (4-core i5, no GPU)

- Model download: 13.5s one time. Load on each start: ~6s.
- `base.en` transcribes a 2–3 second phrase in **1.5–2.0s**. `tiny.en` is
  roughly twice as fast and noticeably less accurate.
- The Intel Smart Sound mic array has a **high noise floor (~0.010 RMS)** —
  that's automatic gain, not a fault. `calibrate()` lands on a ~0.031
  threshold, comfortably under normal speech (0.05–0.2 RMS).
- That floor is why `calibrate()` caps the threshold at 0.06. Four times a
  noisy floor lands above quiet speech, and a Jarvis that never triggers looks
  broken; a few false triggers just get filtered by the wake word.

## Notes on scope

Commands are a **whitelist**. There is deliberately no "run this shell command"
handler — a misheard word shouldn't be able to execute arbitrary code on your
laptop. Shutdown and restart ask for a spoken "yes" and then schedule 30 seconds
out, so `cancel the shutdown` still works.

While Jarvis is speaking, the mic input is discarded, otherwise it hears itself
and answers its own voice.
