# Jinx: an offline voice assistant in a robot head

Jinx is a desk voice assistant that runs on an **NVIDIA Jetson Orin Nano (8 GB)**. You say "Hey Jinx" and ask a question, and she answers out loud in a slightly robotic British voice. Speech recognition, the language model and the voice all run on the Jetson itself. The internet is only used for web search and weather.

She sits in a 3D-printed robot head and starts by herself when plugged in: no keyboard, screen or SSH needed.

![Jinx: a white faceted robot head with one blue eye on a black vented base, between two desk speakers](robot_portfolio/1_hero.jpg)

https://github.com/user-attachments/assets/8dd983ad-900f-4793-afe3-e88f36c8c86f

## What she can do

- **Wake word "Hey Jinx"**: a custom wake word model I trained. Saying "Hey Jinx" while she is talking stops her mid-sentence (barge-in).
- **General conversation** with a local LLM (Qwen 2.5 3B), with her own personality: curious, with opinions and favourites.
- **Web search** for current events, sports results and anything after the model's training cutoff (Tavily, falling back to DuckDuckGo).
- **Weather** for any city (Open-Meteo), with a verdict (cold / comfortable / warm / hot) decided in code.
- **Timers**: several at once, named ("set a pasta timer for 10 minutes"), checked and cancelled by voice, with a chime and spoken alarm.
- **Long-term memory**: "remember that I'm allergic to nuts", "forget that...". Remembered facts survive restarts and are used in every answer.
- **Notes**: "take a note: buy coffee", "read my notes", "delete my last note".
- **Guests**: she assumes she is talking to her owner until someone introduces themselves ("Hi Jinx, I'm Maya"). Guests can chat, add notes and read them, but can't change her memory.
- **Clock**: "what time is it" is answered from the system clock.

## How it works

```
 mic ─► wake word ─► Whisper small ─► code-side handlers ─► Qwen 2.5 3B ─► Piper TTS ─► robot ─► speakers
        (LiveKit,     (speech to text,  (timers, memory,      (via Ollama,    (CPU)        voice
         CPU)          GPU)              notes, guests,        GPU, tool                   effects
                                         clock, weather)       calling)
```

1. **Listening.** `listen.py` reads the USB mic, finds where each phrase starts and ends by loudness, and drops room noise before it reaches Whisper. It checks Whisper's no-speech probability and filters out its known "Thanks for watching." hallucination.
2. **Wake word.** `wake.py` scores every 30 ms block of audio on its own thread with the `hey_jinx.onnx` model, even while the mic is muted for her own speech, which is what makes barge-in possible. After a reply she stays awake for 15 seconds, so follow-up questions don't need "Hey Jinx" again.
3. **Plain code before the LLM.** Timers, memory, notes, guest introductions, the clock and clear weather questions are recognised by regular-expression handlers and answered with fixed code. A 3B model was unreliable at these (wrong numbers, "timer set" without setting one), so the code does them and the LLM only handles conversation.
4. **The LLM.** `assistant.py` builds the system prompt (identity, remembered facts, today's date when relevant) and sends it with up to 12 turns of history to Qwen 2.5 3B through Ollama. Qwen can call the tools in `tools.py`. The reply is streamed, and each sentence is spoken as soon as it is complete.
5. **Speaking.** Piper turns each sentence into speech (`en_GB-southern_english_female-low`). `robot.py` adds a metallic echo and a light ring modulation in numpy at almost no CPU cost. The mic is muted while she talks so she doesn't hear herself.

### Making a 3B model behave

Most of the work went into getting reliable behaviour out of a small model that fits in the memory budget. Every change was tested by replaying sets of real phrasings and counting results:

- **Instructions placed right after a tool result** worked far better than system-prompt rules (4/4 vs 0/3).
- **A search safety net**: when Qwen *promises* to search ("let me check that") without calling the tool, the code runs the search for it. Corrections like "No, I meant..." trigger a separate query-writing call before answering (5/5 corrections searched).
- **Concrete examples beat rules** for personality: flat "help-desk" replies dropped from 13/21 to 6/21.
- **Spoken-output guards**: replies are capped at 3 sentences unless you ask for more. Sentences that read out tool names, or quote a temperature when no weather lookup ran, are not spoken.

## Hardware

| Part | Notes |
|---|---|
| NVIDIA Jetson Orin Nano Super, 8 GB | JetPack 6.2.1 (Ubuntu 22.04), boots from an NVMe SSD |
| USB microphone | found by name, default `"USB PnP"` (`--device`) |
| USB speakers | found by name, default `"AB13X"` (`--speakers`) |
| 3D-printed robot head | PLA, printed on a Bambu Lab A1 mini; see [Robot head](#robot-head) |

**Memory is the real constraint.** CPU and GPU share 8 GB. Ubuntu uses ~3.1 GB, and with Qwen (~2.2 GB) and Whisper loaded about 1.2 GB is left. That is why she runs a 3B model. Qwen 3 4B was tested and rejected: it needed ~1 GB more and the Ollama service was killed for running out of memory.

## Wake word

The "Hey Jinx" model (`voice_assistant/wakewords/hey_jinx.onnx`) was trained with [livekit-wakeword](https://github.com/livekit/livekit-wakeword) in Google Colab using `voice_assistant/training/hey_jinx_livekit.ipynb`. The notebook uses synthetic voices for the positive clips and 13 sound-alike phrases ("hey jenny", "high jinks", "you jinxed it", ...) as hard negatives.

The runtime is LiveKit's Apache-2.0 inference code, copied into `voice_assistant/lkwake/` (numpy + onnxruntime only). Compared with openWakeWord on the same synthetic test clips, it caught the wake word over Jinx's own voice far more often (24/24 vs 16/24), used ~3.5% of a CPU core instead of ~22%, and has a licence that allows commercial use. In live testing the custom model caught 9 of 9 "Hey Jinx" calls, 4 of them while she was talking.

## Setup

These are the steps for a Jetson Orin Nano with JetPack 6. Other Linux machines with an NVIDIA GPU should work with small changes.

1. **Ollama and the model**
   ```bash
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull qwen2.5:3b
   ```
2. **Python packages** (Python 3.10). `torch` must be NVIDIA's Jetson build with CUDA support. Install that first, then:
   ```bash
   cd voice_assistant
   python3 -m pip install --user -r requirements.txt
   ```
3. **Piper voice.** Download `en_GB-southern_english_female-low.onnx` and its `.onnx.json` from the [Piper voices](https://huggingface.co/rhasspy/piper-voices) collection into `voice_assistant/voices/`, then set `VOICE` near the top of `assistant.py` to that path.
4. **Search API key.** Copy `.env.example` to `.env` and add a [Tavily](https://tavily.com) key (the free tier is enough). Without it, search falls back to DuckDuckGo.
5. **Make her yours.** The owner's name is `USER` in `memory.py`, the default weather city is `HOME_CITY` in `tools.py`, and names Whisper should recognise go in `WHISPER_HINT` in `listen.py`.

### Running

```bash
python3 assistant.py                     # normal use: say "Hey Jinx, ..."
python3 assistant.py --text              # type instead of talking
python3 assistant.py --wake-word none    # always listening, no wake word
python3 listen.py --list-devices         # find your mic's name
python3 voice_lab.py --robot             # audition voices and robot effects
```

**Start at boot.** `jinx.service` runs her as a systemd service that waits for Ollama and restarts her if she crashes. Edit the user and paths in it, then:

```bash
sudo cp jinx.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now jinx
journalctl -u jinx -f                    # watch the log
```

She is ready about a minute after power-on.

### Memory and notes files

Jinx creates two files herself the first time they're needed. Neither has to exist when she starts:

- `memory.json`: facts about the owner, saved when you say "remember that..." and removed with "forget that...". These facts are added to every prompt, so Jinx can use them in any answer.
- `notes.json`: a notes / to-do list, saved with "take a note..." and read back with "read my notes". Notes aren't added to the prompt; Jinx reads them back only when asked.

Both are plain JSON and can be edited by hand. They hold personal data, so `.gitignore` keeps them out of the repository, along with `.env`.

## Code layout

| File | What it does |
|---|---|
| `voice_assistant/assistant.py` | Main program: turn loop, prompt building, Ollama streaming, search safety net, speech output, barge-in |
| `voice_assistant/listen.py` | Mic capture, phrase detection, noise filtering, Whisper |
| `voice_assistant/wake.py` | Wake word detection on its own thread |
| `voice_assistant/tools.py` | Weather, web search, timers, and the tool definitions given to Qwen |
| `voice_assistant/memory.py` | Long-term facts (`memory.json`) |
| `voice_assistant/notes.py` | Notes list (`notes.json`) |
| `voice_assistant/people.py` | Who is talking: owner or guest |
| `voice_assistant/robot.py` | Robotic voice effects (numpy) |
| `voice_assistant/voice_lab.py` | Tool for auditioning Piper voices and effects |
| `voice_assistant/lkwake/` | LiveKit wake word runtime (Apache-2.0, unchanged) |
| `voice_assistant/training/` | Colab notebook that trained "Hey Jinx" |
| `voice_assistant/jinx.service` | systemd unit for starting at boot |
| `robot_head/params.py` | Every dimension of the head, in one file |
| `robot_head/build.py` | Builds all the parts and exports them to `robot_head/output/` |
| `robot_head/check_fit.py` | Checks for collisions and that every snap holds |
| `robot_head/render.py`, `robot_head/guide_images.py` | Preview renders and the assembly guide pictures |
| `robot_portfolio/` | Build photos |

## Robot head

I designed the head as a case for the Jetson. The board sits in the base with its ports facing the back, and the head sits on a louvred neck above the fan. It stands about 195 mm tall and **snaps together by hand, with no glue, screws or inserts**.

### Build progress

| | |
|:---:|:---:|
| <img src="robot_portfolio/2_before_and_parts.jpg" width="400" alt="The Jetson out of its old white mesh case, next to the printed front shell, black base, blue optic and red side plate"> | <img src="robot_portfolio/3_printing.jpg" width="400" alt="The white back half of the head on the bed of a Bambu Lab A1 mini"> |
| **1. Before, and the first parts.** The old mesh case (top right), the Jetson, and the first printed parts of the head. | **2. Printing.** The back half of the head on the A1 mini, with its rear vents facing down. |
| <img src="robot_portfolio/4_new_base.jpg" width="400" alt="The Jetson seated in the black printed base, fan facing up"> | <img src="robot_portfolio/5_finished_angle.jpg" width="400" alt="The finished head from an angle, showing the red louvred side plate"> |
| **3. The new base.** The Jetson in its bay, with vents on the front and sides. | **4. Finished.** Assembled on the desk between its speakers. |

### Design

- **Parametric CAD in Python.** The parts are written in [build123d](https://github.com/gumyr/build123d), with every dimension in [`params.py`](robot_head/params.py). Changing a clearance or mirroring the face is a one-line edit.
- **Snap joints.** Double-ended pins join the two halves of the head and the neck, and rivets hold the neck to the base. These flexing parts are separate pieces printed flat, so they bend along the layers instead of splitting between them.
- **Held without screws.** The Jetson slides under two tabs at the port wall, and a snap-in stop locks it in place. Closing the head traps the side plate and ear bar, and a spring bar holds the eye and visor.
- **Cooling.** PLA softens at around 55 to 60 °C, so the base has intake slots in the floor and vents on three sides, and the neck and head are vented too.
- **Checked before printing.** [`check_fit.py`](robot_head/check_fit.py) looks for collisions between the parts, the board and the space for its plugs, then pulls each part 1 mm to confirm that something holds it. The current design has 0 collisions and passes all 37 hold checks. I also printed a small port-wall piece and a snap joint first to test the real fit.

![Exploded view of every part of the head, neck and base](robot_head/assembly_guide/exploded.png)

### Print and assemble

**[Assembly guide (PDF)](robot_head/assembly_guide.pdf)**: ten illustrated steps, plus how to open it again and how to fix a tight or loose snap.

Every part fits a 180 mm bed and prints without supports. The print files are in [`output/3mf/`](robot_head/output/3mf), and the whole assembly is in [`assembly.step`](robot_head/output/assembly.step). Some file names say `silver` because that was the original colour plan; the colours below are the ones in the photos.

| Part | Quantity | Colour | 3MF file |
|---|---|---|---|
| Head front | 1 | white | [head_front_white](robot_head/output/3mf/head_front_white.3mf) |
| Head back | 1 | white | [head_back_white](robot_head/output/3mf/head_back_white.3mf) |
| Visor | 1 | black | [visor_black](robot_head/output/3mf/visor_black.3mf) |
| Optic (the eye) | 1 | blue | [optic_blue](robot_head/output/3mf/optic_blue.3mf) |
| Optic ring | 1 | white | [optic_bezel_silver](robot_head/output/3mf/optic_bezel_silver.3mf) |
| Spring bar | 1 | black | [optic_retainer_black](robot_head/output/3mf/optic_retainer_black.3mf) |
| Side plate | 1 | red | [side_plate_silver](robot_head/output/3mf/side_plate_silver.3mf) |
| Ear bar | 1 | red | [ear_bar_silver](robot_head/output/3mf/ear_bar_silver.3mf) |
| Neck | 1 | black | [neck_silver](robot_head/output/3mf/neck_silver.3mf) |
| Base | 1 | black | [base_silver](robot_head/output/3mf/base_silver.3mf) |
| Board stop | 1 | black | [board_stop_black](robot_head/output/3mf/board_stop_black.3mf) |
| Pin | 8 | black | [pin_x8_black](robot_head/output/3mf/pin_x8_black.3mf) |
| Rivet | 4 | black | [rivet_x4_black](robot_head/output/3mf/rivet_x4_black.3mf) |
| Foot | 4 | black | [foot_x4_black](robot_head/output/3mf/foot_x4_black.3mf) |

The pin, rivet and foot files each hold one piece, so print the quantity shown. Print the two test pieces first: [fit_test](robot_head/output/3mf/fit_test.3mf) checks the ports against your board, and two copies of [snap_test_x2](robot_head/output/3mf/snap_test_x2.3mf) joined with one pin check the snaps. If a snap is too tight or too loose, change `SNAP_GAP` or `SNAP_BUMP` in `params.py`.

To change the design and rebuild it on a PC:

```bash
cd robot_head
python -m pip install -r requirements.txt
python check_fit.py                      # collisions and snaps
python build.py                          # replaces the files in output/ (also exports STL)
```

The board clearances and port positions came from an existing Jetson case that I had printed and knew would fit. I don't know who designed that case, so its files are not included here. The head is my own design.

## Known limitations

- Open-ended chat is fine but not great for a 3B model: it sometimes mixes up who's who, invents small details, or gets arithmetic wrong. Task handling (timers, memory, notes, search, weather) is the reliable part.
- Whisper sometimes mishears uncommon names. Add them to `WHISPER_HINT`.
- "Hey Jinx" can be missed while she is speaking loudly, because her own voice masks it. Proper echo cancellation would fix that.
- Timers are kept in memory and are lost on restart.
- There is a noticeable pause between a request and her reply. Everything runs in sequence on the Jetson: she waits for you to stop talking, then Whisper transcribes, Qwen writes the reply and Piper speaks it. Web searches take longer because of the extra lookup. To shorten the wait, she speaks each sentence as soon as it's ready, and simple requests like timers and the clock skip the language model.

## Credits and licences

- [Qwen 2.5](https://github.com/QwenLM/Qwen2.5) via [Ollama](https://ollama.com), [OpenAI Whisper](https://github.com/openai/whisper), [Piper](https://github.com/rhasspy/piper) and its voices, [Open-Meteo](https://open-meteo.com), [Tavily](https://tavily.com) and [ddgs](https://github.com/deedy5/ddgs). Each is used under its own licence. Models and voices are downloaded separately and are not part of this repository.
- `voice_assistant/lkwake/` and the wake word model are built on [livekit-wakeword](https://github.com/livekit/livekit-wakeword) (Apache-2.0; see `lkwake/LICENSE` and `lkwake/NOTICE`).

This project's own code and the robot head design are released under the [MIT License](LICENSE). `voice_assistant/lkwake/` stays under Apache-2.0.
