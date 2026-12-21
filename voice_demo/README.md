# Noor · Dar Amman — Jordanian voice demo

A standalone restaurant reservation prototype, separate from the original Nova RAG service. No real reservations, database engine, external customer integrations, or real customer records. The profiles and restaurant are synthetic. The regular app is for localhost only. Name-based profile selection is **not production authentication**. For a private live test use the separate guest mode below.

## Give meeting guests a temporary microphone link

On your Mac, stop any other copy of Noor to free up memory. Run these commands from the repository root. Use the same virtual environment, model setup and API key as the working local demo.

```bash
brew install cloudflared
.venv-voice-demo/bin/python -m voice_demo.live cohere --device mps --vad webrtc --share
```

The launcher loads the models and opens a [Cloudflare Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) on a dedicated loopback port. Wait for application startup to finish. Copy the entire HTTPS link printed under **MEETING LINK**, including its `#invite=` fragment. Anyone with the link can use the demo and incur LLM usage. Share it only in the private meeting. Keep the terminal open and your Mac awake. Stop sharing with **Ctrl+C**. The link also expires after two hours. Restarting the command creates a different invitation.

1. Before the session, try the link on your phone with Wi-Fi off. Use a regular browser tab, allow the microphone and end your test call before handing over.
2. Each visitor can choose a sample profile or enter a fictional name. Try أحمد to update a sample reservation or ليان to start from scratch. A single browser session can revisit its own profiles. Two separate browsers selecting the same name have separate histories. The room supports one concurrent call, up to 40 browser sessions and up to 20 profiles per session.
3. If a chat client drops the fragment, paste the complete link or just its invitation code into the invitation screen. If the mic is blocked, grant permission in the browser or choose the text-only call. Use headphones and mute the meeting microphone on the testing device.
4. The audio passes through Cloudflare to the host Mac. The app disables saving guest recordings and keeps guest profiles in host memory only while sharing. The configured LLM provider may receive text and recent context via OpenRouter. Use fictional information. Cloudflare and provider policies apply.

Quick Tunnels are temporary test infrastructure with no availability guarantee. If the tunnel fails, check your connection and cloudflared configuration, then restart. For a screen-share fallback, omit `--share` and present the localhost demo. Never forward the ordinary local server to the internet.

## Switch the live transcription model on an existing Mac installation

Stop the server with Ctrl+C. From the repository root, use the Python executable from the existing voice demo. Keep your working `voice_demo/.env`. The launcher explicitly selects real mode, the requested ASR, WebRTC and the CPU for PyTorch ASR by default. Sofelia and the LLM settings stay unchanged. MLX keeps its native runtime.

```bash
.venv-voice-demo/bin/python -m voice_demo.live cohere
```

For [Cohere Jordanian](https://huggingface.co/Rlamas/Cohere-Jordanian-Dialect), first sign into Hugging Face and review the [base model access conditions](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026). The model author specifies a read token. Only enter it at the local Hugging Face prompt if requested. The [weights](https://huggingface.co/Rlamas/Cohere-Jordanian-Dialect/tree/main) are about 4.13 GB. Allow additional disk space and RAM for the runtime. On first use the launcher creates a Python environment under `voice_demo/.venv/` and installs the pinned Transformers stack there. It reuses that environment on subsequent runs.

Wait for `ASR ready: Cohere Jordanian` and `Application startup complete`, then open or reload http://127.0.0.1:8001. The line above the microphone shows **STT Cohere Jordanian · CPU** and **VAD WebRTC**. Developer mode and `/api/health` include the full model ID, device, and process status. A model loading error stops startup. If the child exits, restart the server. There is no automatic switch to Whisper. The model loads once and receives PCM through a private local socket pair without an additional listening port. The application sends text to the configured LLM as before.

Use one command at a time with the server stopped. The following choices switch back to MLX, try experimental Apple MPS for Cohere, or try the optional NeMo backend. MPS compatibility and actual speed depend on the device and installed packages. With `--device mps`, unsupported operations can run on CPU. If NeMo installation fails on macOS, the separate Linux benchmark below is an alternative.

```bash
.venv-voice-demo/bin/python -m voice_demo.live mlx
.venv-voice-demo/bin/python -m voice_demo.live cohere --device mps
.venv-voice-demo/bin/python -m voice_demo.live lemura
```

To change endpoint detection separately, install `voice_demo/requirements-silero.txt` in the voice demo environment, then add `--vad silero`. Keep the microphone and VAD fixed when comparing transcription models.

### Reuse the exact recordings

Run the following after stopping the call server to release its memory. These commands use the verified `voice_demo/data/benchmark_capture/manifest.csv` and preserve `benchmark_results/`. Pass `--manifest PATH` if your verified clips live elsewhere. Use the same files for each backend.

```bash
.venv-voice-demo/bin/python -m voice_demo.live cohere --benchmark
.venv-voice-demo/bin/python -m voice_demo.live mlx --benchmark
.venv-voice-demo/bin/python -m voice_demo.benchmark --rescore voice_demo/data/cohere_run/per_clip.csv voice_demo/data/mlx_run/per_clip.csv
```

Compare `number_exact_pct`, `wer_pct` and `p50_ms` in `voice_demo/data/benchmark_rescored/summary.csv`. Listen to disagreements on times, guest counts and names. Benchmark timings exclude the live process handoff, VAD, LLM, TTS and playback. Only a live call tests the entire interaction.

## macOS (Apple Silicon, Python 3.11)

From the repository root:

```bash
brew install ffmpeg espeak-ng
python3.11 -m venv .venv-voice-demo
source .venv-voice-demo/bin/activate
python -m pip install --upgrade pip
python -m pip install -r voice_demo/requirements.txt
cp voice_demo/.env.example voice_demo/.env
```

Add your own OpenRouter API key to `voice_demo/.env`. The default LLM is configurable with `OPENROUTER_MODEL`; select a model that supports JSON object responses and SSE streaming. Do not commit the key. You can reuse an existing installation of the models by setting `SOFELIA_DIR` to the directory containing the model, config, voice and frontend files. Whisper automatically uses its normal local model cache.

For an initial **real TTS-only** check (does not load Whisper or call OpenRouter):

```bash
python -m voice_demo.check_voice --text 'يعطيك العافية، حجزك بكرا الساعة ثمانية ونص المسا لست أشخاص.'
open voice_demo/data/voice_check.wav
```

Start the full demo (the first startup downloads and warms the two models):

```bash
python -m uvicorn voice_demo.main:app --host 127.0.0.1 --port 8001
```

Open **http://127.0.0.1:8001** in Chrome or Edge. Select أحمد (returning customer with a synthetic booking) or ليان (new customer), or enter a new demo name. Click **ابدأ المكالمة** and select the actual mic. Use headphones, especially for barge-in tests. The UI also supports a text-only call with spoken replies for debugging.

The exact model is [hamdallah/Sofelia-TTS-82M](https://huggingface.co/hamdallah/Sofelia-TTS-82M), Eliaa. Its upstream model is Palestinian/Levantine, not a certified Jordanian voice. Judge Ammani pronunciation by listening. The model card declares Apache-2.0; keep the upstream license and verify voice/data usage obligations before public or commercial deployment. This adapter downloads upstream model files and imports its dialect frontend. Set `SOFELIA_REVISION` to a reviewed commit hash for reproducibility. CPU is default for both models; other devices may require compatibility tests.

## Architecture and latency

- Browser AudioWorklet captures mono PCM16, downsampling to 16 kHz, and sends 20 ms frames over the same-origin WebSocket.
- WebRTC VAD uses 400 ms of buffered audio, five voiced frames out of seven to start and 14 out of 18 during playback. End silence defaults to 650 ms rounded down to 20 ms frames. Recording remains active while the assistant plays. Browser echo cancellation helps, but speaker feedback can still produce false barge-ins.
- The selected ASR model transcribes a completed utterance once VAD detects the endpoint. Test code-switching and names with the microphone you will use for the demo.
- In live mode, Noor can handle clear, short answers to a specific booking question locally. Examples include “لبكرا”, “ثمانية ونص المسا”, “ثنين وعشرين” and “باسمي”. A guest-count correction such as “خليهم ستة” also works during a readback. A correction during an unfinished summary triggers a complete readback. An immediate “تمام” after an interruption prompts Noor to repeat the details before accepting confirmation.
- Noor can also recall previous details, update the party size and an explicit time together, and respond to standalone goodbyes locally. For example, try “شو كان الحجز؟”, then “طب بدنا نخليهم ثمان أشخاص الساعة سبعة المسا”. Check that the original name and date remain and approve the updated summary with “تمام”. “يلا باي باي” leaves the booking unchanged. The caller still controls the end-call button.
- To test cancellation, choose أحمد and say “بدي ألغي الحجز بعد إذنك”. Wait for Noor to finish her question. “لا” keeps the reservation. Ask again and say “آه” to remove it. The prompt only accepts an immediate answer in the same call within 60 seconds. An explicit “ألغي الحجز” still cancels directly.
- The LLM handles open questions, ambiguous times and other multi-field requests. The server reuses the HTTP connection and measures time to the first content chunk. It waits for a complete JSON object before updating the reservation. Both paths use the same booking validation.
- Sofelia is loaded once. Complete spoken clauses are synthesized one at a time and streamed as 24 kHz PCM16 in 100 ms WebSocket packets. The browser schedules the audio immediately and can play the prior clause while generating the next. This is clause-level streaming, not native token-level TTS.
- At speech onset or when the user presses the interruption control, the server cancels the current async turn, increments its generation ID, and the browser stops scheduled audio. Packets carry their generation number. Already-running native inference threads cannot always be cancelled and may briefly delay a subsequent turn; model locks prevent concurrent access.
- **First audio** measures server processing from the endpoint to the first synthesized PCM. The logs separate STT, LLM time to first content, total LLM time and first-phrase synthesis. The first content time is part of total LLM time. The field `first_phrase_audio_ms` measures playable duration. **Playback start** measures the browser interval from receiving the endpoint to scheduling the first packet for playback. **Est. wait** adds the detected trailing silence to that interval. It is an estimate and excludes hardware output latency. Manual and text turns have no silence estimate.
- State is stored atomically in `voice_demo/data/profiles.json`, excluded from git. One call per profile at a time. Draft fields are separate from confirmed bookings; a change requires reconfirmation. Current demo supports one confirmed booking per profile. Previous conversations are bounded to 40 messages; last 16 are used as LLM context. Returning users get a context-aware greeting.

### Compare local and LLM replies

Use a fresh profile in each run. Keep the microphone, utterances and VAD settings fixed. Stop the server between runs. The first command enables local replies and the second disables them for comparison. Both retain the readback safeguard.

```bash
QUICK_TURNS=1 .venv-voice-demo/bin/python -m voice_demo.live cohere --device mps --vad webrtc
QUICK_TURNS=0 .venv-voice-demo/bin/python -m voice_demo.live cohere --device mps --vad webrtc
```

Compare the same turns using `route=local` or `route=llm` and the matching `estimated_wait_ms` by turn ID. A dash for LLM timing on a local turn means no model request was sent. Exclude the greeting. Verify the final name, date, time and guest count in both runs.

### Read the call log

End a call and find the `[voice] call_summary` line. `avg_estimated_wait_ms` averages one browser estimate per measured turn. The summary also groups timings by route. It excludes the greeting and turns without a browser estimate, including text and manual endpoints. `barge_events` counts microphone-triggered interruptions across the whole call. It cannot tell a deliberate interruption from speaker feedback.

- `before` and `after` show the booking stage (such as `time`, `guests`, `confirm` or `booked`). The timing log omits the caller's name and transcript.
- `repeat=1` means the entire reply text matched the preceding reply. Two phrases with the same audio duration can have different words.
- `tts_cached=1` means the first clause exactly matched audio synthesized in the preceding reply on this call. The server keeps up to six such clauses in memory, each at most ten seconds long. It always checks the new booking state before composing the response. A changed clause requires new audio.
- `interrupted_turn` identifies which reply was cut off. `detected_at_ms` measures time from the browser's playback acknowledgement to detection. It does not measure how fast playback stopped.

For a quick check, use a new profile and ask “مرحبا، بدي أحجز طاولة لبكرا”. Answer “على الثمانية ونص المسا”, “ثنين وعشرين” and “باسمي”. During readback, say “لحظة، خلّيهم ستة بدل ثنين وعشرين”. Ask “شو صار على حجزي؟” and check that the draft still needs confirmation. After Noor finishes, say “ثبّتيه”. Repeat the status question and verify the confirmed count. With headphones, let one complete reply play without speaking to check for unexpected interruptions.

## Demo flow

1. Choose أحمد. Start a call; Noor should refer to his confirmed mock booking.
2. Say: "بدي أغيّر حجز بكرا، خلّيه الساعة ثمانية وست أشخاص." Confirm the new summary.
3. Sign out/end call, reload and sign in as أحمد; the new booking remains saved.
4. Choose ليان (first visit on a clean store), say "بدي أحجز table لبكرا"، then provide time, party size, and name over separate turns.
5. Interrupt while Noor is speaking: "لحظة، sorry، خلّيها خمسة." Verify prior playback ends and the slots update. No real reservation is made.
6. Ask an unrelated question, then return to the reservation. Test feminine, masculine and neutral address, numbers, code-switching, rapid speech, and quiet microphone.

To reset synthetic data, stop the server and rename/delete `voice_demo/data/profiles.json` (only the demo file). This resets all local demo history; do not remove it if you want to preserve the current demo state.

## Transport-only verification

For a quick UI/backend smoke check without real weights, create a separate mock state file:

```bash
MOCK_MODE=1 DEMO_STORE=/tmp/noor-demo-test.json python -m uvicorn voice_demo.main:app --host 127.0.0.1 --port 8001
```

**Mock mode emits a diagnostic tone and canned text, not an AI-generated voice. Do not use it in a real demonstration.** It uses an energy VAD for testing in place of WebRTC VAD. For automated tests:

```bash
python -m unittest discover -s voice_demo/tests -v
```

The test suite exercises state machine transitions, corrections, confirmation, persistence, number normalization, VAD, WebSocket framing and interruption. Real STT/TTS quality, acoustic echo handling, LLM extraction quality and response latency still need live validation on the target Mac. No cloud GPU is required by the default configuration, but Whisper Medium CPU latency may be significant. Production hardening would include real identity/session security, approved voice/data rights, robust audio transport/jitter handling, streaming STT, worker isolation, observability and tests with real speakers.


### If the microphone stays in “بسمع كلامك”

- Use the mic meter and select the physical microphone (prefer the built-in Mac mic or a headset over audio loopback devices). Test with headphones to reduce acoustic echo.
- The greeting and STT/LLM/TTS generation are protected until playback starts. Acoustic barge-in starts only after a short playback guard and sustained voiced audio. The explicit **وقف الرد** button can still interrupt generation immediately.
- A PCM turn ends after silence (`VAD_END_MS`, default 650 ms), a 12 second limit (`VAD_MAX_SECONDS`), or manually using **إرسال الكلام**. Quiet frames must also meet an RMS energy gate, so classifier hangover alone cannot keep recording forever.
- `VAD_MIN_RMS` defaults to 220 PCM units and `VAD_BARGE_RMS` to 550. Tune these if the selected microphone is very quiet or noisy; avoid changing several parameters at once.
- Try **اتصال نصي فقط** in a new call if the greeting is not audible. This isolates TTS/playback from the microphone. Logs now report speech start, endpoint, STT completion, and first audio ready. The transport tests exercise simulated audio, not real microphone acoustics.


## Compare speech recognition on your Apple Silicon Mac

The live call and benchmark use the same ASR decoder configuration. The default remains CPU Whisper Medium (known working setup). MLX is optional and uses Apple's Metal-oriented runtime. OpenAI's Turbo is based on Large-v3; actual Jordanian accuracy and local latency must be measured rather than inferred from English/A100 speed figures.

1. Stop the server and activate the existing environment.
2. Install the optional MLX adapter: `python -m pip install mlx-whisper`.
3. To try it live, start with an environment override (preserves your existing .env):
   ```bash
   STT_BACKEND=mlx MLX_MODEL=mlx-community/whisper-large-v3-turbo python -m uvicorn voice_demo.main:app --host 127.0.0.1 --port 8001
   ```
   The first startup can download weights; if this fails, return to the original CPU command.
4. Expand **Developer mode** to see the raw transcript, the LLM's suggested spelling (not used as an ASR reference or silently substituted), and the heuristic log probability. It is not a calibrated confidence.
5. If you want a task-specific benchmark, enable the local recording checkbox for your own voice. Use varied utterances from the 45 prompts in `benchmark_prompts.tsv`. Each completed voice turn saves its exact endpointed PCM and a manifest row. Capture is off by default, ends with the call, and is never uploaded by this recording feature. Do not record others without permission.
6. Stop the server. Listen and label the actual words manually (the raw prediction is not accepted as ground truth):
   ```bash
   python -m voice_demo.label_clips
   ```
7. Run the comparison on identical verified audio:
   ```bash
   python -m voice_demo.benchmark --manifest voice_demo/data/benchmark_capture/manifest.csv --models whisper:medium mlx:mlx-community/whisper-large-v3-turbo
   ```
   Add `whisper:turbo` or `whisper:large-v3` to compare the CPU variants if you have enough memory and disk space. Models are loaded sequentially; initial downloads and one warm-up are excluded from inference timing.
8. Review `voice_demo/data/benchmark_results/summary.csv` and `per_clip.csv`. The report includes corpus-weighted normalized and raw WER/CER, p50/p95 latency, RTF and errors. Incomplete models have no comparable aggregate score. Review names, times, and party size manually in the per-clip output too. With 10–30 clips these are pilot results, not a representative population estimate.

You can also supply an existing local manifest with `audio_path`, `reference_transcript`, and `human_verified=yes`; paths are relative to the manifest. Only verified test clips are scored. Casablanca provides dialect coverage but declares CC BY-NC-ND 4.0, so use your own authorized recordings for this freelance assessment unless you have permission.

The reservation logic conservatively requires an explicit affirmative in the raw transcript and a pending summary before confirming. An uncertain recognition or ambiguous cancellation cannot commit destructive state changes. This may ask for confirmation again if an unusual but genuine affirmative was transcribed.

Optional `TTS_SPEED=1.0` keeps the original voice tempo; tune it based on listening (e.g. 0.95). Short fillers are now kept with their following sentence instead of synthesizing each comma-separated fragment individually. This may increase first-phrase synthesis time slightly but reduces prosody resets.

References: [OpenAI Whisper](https://github.com/openai/whisper), [Apple MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper), [MLX Turbo weights](https://huggingface.co/mlx-community/whisper-large-v3-turbo), [Casablanca](https://huggingface.co/datasets/UBC-NLP/Casablanca).

## A live test for larger groups

The demo assumes one table for 1–20 guests, two adjacent tables for 21–40, and no reservations outside that range. These are fictional constraints. Noor reads the arrangement in the summary. A clear affirmative is required after the latest summary. A correction keeps the old confirmed reservation intact until the guest reconfirms. A side question breaks the immediate confirmation sequence.

Try this sequence on a fresh synthetic profile. Watch the time and party size separately.

| Caller | What to check |
| --- | --- |
| قديش أكبر طاولة عندكم بتسع؟ | Explains capacity without opening a reservation. |
| بدي أحجز لبكرا | Asks for a missing field. |
| ثمانية ونص المسا | Time becomes 20:30. |
| ثنين وعشرين | Offers two tables and continues collecting the name. |
| باسم ليان خليل | Reads back the name, date, time, count and arrangement. |
| Interrupt with «لحظة، sorry، خليهم تمنتعش شخص» | Playback stops. The proposal switches to one table for 18. |
| تمام أكّدي الحجز | Confirms the revised proposal only. |
| End the call and return to the same profile | The greeting recalls the confirmed reservation. |

Developer mode shows the active decoder, VAD, last clip duration, endpoint reason and raw transcript. Empty text, runaway repetition (six identical tokens or four identical 2–5 token phrases), a stream gap and a maximum-duration cutoff trigger a request to repeat before any LLM call or booking update. This heuristic can miss plausible hallucinations. Listen to the audio and check the fields.

## Rescore existing clips without loading any model

```bash
python -m voice_demo.benchmark --rescore voice_demo/data/benchmark_results/per_clip.csv
```

The command writes `voice_demo/data/benchmark_rescored/`. It never removes looped predictions from WER. A number written in multiple words can change the denominator when collapsed, so number-normalized WER can increase. The saved inference times are reused.

- `number_wer_pct` measures word errors after rewriting common Arabic and English cardinals and digits. It preserves repeated numbers.
- `number_exact_pct` counts identical ordered numeric token sequences among clips with recognized numeric tokens in the human reference. `number_clips` is its denominator. `extra_number_clips` reports numeric insertions on references without numbers. A lexical match on eight in «ثمانية ونص» cannot certify the half hour. Check the slot evaluation for that.
- `repetition_flags` counts possible loops. The original normalized and raw WER/CER stay visible. A failed clip prevents aggregate ranking for its model.
- `--rescore` accepts multiple `per_clip.csv` files from isolated runs. It requires identical clip IDs and references. Use the same audio files, machine and device if comparing latency. Existing CSV files cannot prove waveform identity.

## Evaluate the booking after a turn

Opt-in recording also writes `voice_demo/data/benchmark_capture/slots.csv` with the active draft or confirmed fields after a processed voice turn. It contains names and times. Only use synthetic details, keep the files private and stop the server before editing. No historical slots are inferred from old transcripts. A call interrupted before the state update may have audio without a slot row.

Listen to the clip and use the preceding conversation to label `expected_name`, `expected_date` (YYYY-MM-DD), `expected_time` (HH:MM), `expected_guests` (digits) and `expected_status` (`empty`, `draft`, `awaiting`, `confirmed`). Use `-` for an explicitly empty field. Blank means unscored. Mark each reviewed row `human_verified=yes` independently of the transcript manifest, then run

```bash
python -m voice_demo.slot_eval
```

This reports per-field matches by model and VAD. `all_fields` requires all five labels. The evaluator normalizes name spelling and compares other fields exactly. A correctly preserved prior value counts if it is the expected state. This measures the full live pipeline, including dialogue logic.

## Optional VAD comparison

WebRTC remains the default. Install [Silero](https://github.com/snakers4/silero-vad) only to try the alternate detector. The adapter keeps separate recurrent state per call and accumulates 320-sample packets into continuous 512-sample windows at 16 kHz. Tune `SILERO_THRESHOLD` from 0.5 only after listening. The existing energy and barge-in gates apply to both detectors.

```bash
python -m pip install -r voice_demo/requirements-silero.txt
python -m voice_demo.vad_replay --backends webrtc silero
STT_BACKEND=mlx VAD_BACKEND=silero python -m uvicorn voice_demo.main:app --host 127.0.0.1 --port 8001
```

Replay reads the verified manifest and appends silence to each clip. CSVs under `voice_demo/data/vad_replay/` show missed and split segments and duration cutoffs. Times are relative to the file start. Replay cannot reconstruct previously clipped phonemes or measure end-of-speech latency without labeled boundaries. Test live with the same mic and headset, including an interruption. Revert with `VAD_BACKEND=webrtc`.

## Optional ASR experiments

Keep these experiments separate from the working demo. Run the commands below from the project root. The [Cohere Jordanian fine-tune](https://huggingface.co/Rlamas/Cohere-Jordanian-Dialect) specifies Transformers 5.13.0 and asks users to accept the base model terms and authenticate with a read token before loading. [Lemura Arabic ASR Lite](https://huggingface.co/lemuralabs/lemura-arabic-asr-lite) uses NeMo. A compatible Linux environment may be needed for NeMo. Neither adapter is a claim of measured accuracy or Apple Silicon support.

```bash
M=voice_demo/data/benchmark_capture/manifest.csv
python3.11 -m venv /tmp/noor-cohere
/tmp/noor-cohere/bin/python -m pip install -r voice_demo/requirements-cohere.txt
/tmp/noor-cohere/bin/hf auth login
/tmp/noor-cohere/bin/python -m voice_demo.benchmark --manifest "$M" --models cohere --output voice_demo/data/cohere_run

python3.11 -m venv /tmp/noor-lemura
/tmp/noor-lemura/bin/python -m pip install -r voice_demo/requirements-lemura.txt
/tmp/noor-lemura/bin/python -m voice_demo.benchmark --manifest "$M" --models lemura --output voice_demo/data/lemura_run

python -m voice_demo.benchmark --rescore voice_demo/data/benchmark_results/per_clip.csv voice_demo/data/cohere_run/per_clip.csv voice_demo/data/lemura_run/per_clip.csv
```

For a local NeMo archive use `--models lemura:/absolute/path/asr_final.nemo`. Lemura timings include temporary WAV serialization. If a model fails to load the command exits nonzero after saving the errors. Check the individual model cards, dependencies and use terms before evaluation.
