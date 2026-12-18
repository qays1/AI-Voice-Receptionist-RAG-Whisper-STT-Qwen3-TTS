# Noor · Dar Amman — Jordanian voice demo

A standalone restaurant reservation prototype, separate from the original Nova RAG service. No real reservations, database engine, external customer integrations, or real customer records. The profiles and restaurant are synthetic. The demo is intended to run on localhost only; name-based profile selection is **not production authentication**.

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
- Server WebRTC VAD: 300 ms pre-roll, four voiced frames to start, configurable end silence (650 ms default), short false-trigger rejection. Recording remains active while the assistant plays. Browser echo cancellation helps, but speaker feedback can still produce false barge-ins.
- Whisper Medium transcribes a completed utterance asynchronously. This is endpointed STT, **not incremental Whisper transcription**. Arabic is specified; code-switch accuracy needs real audio testing.
- The LLM uses streaming SSE JSON. Only the validated complete JSON updates reservation state and generates the response, avoiding spoken claims based on partial JSON. First-token latency is measured, but partial JSON is not read aloud.
- Sofelia is loaded once. Complete spoken clauses are synthesized one at a time and streamed as 24 kHz PCM16 in 100 ms WebSocket packets. The browser schedules the audio immediately and can play the prior clause while generating the next. This is clause-level streaming, not native token-level TTS.
- At speech onset or when the user presses the interruption control, the server cancels the current async turn, increments its generation ID, and the browser stops scheduled audio. Packets carry their generation number. Already-running native inference threads cannot always be cancelled and may briefly delay a subsequent turn; model locks prevent concurrent access.
- First-audio metric begins at VAD endpoint (or text receipt) and ends when the first synthesized audio is ready. The browser reports scheduled playback latency from receipt of transcribing/thinking. Neither metric includes the preceding endpoint silence. Use real-device measurements rather than claiming a fixed latency.
- State is stored atomically in `voice_demo/data/profiles.json`, excluded from git. One call per profile at a time. Draft fields are separate from confirmed bookings; a change requires reconfirmation. Current demo supports one confirmed booking per profile. Previous conversations are bounded to 40 messages; last 16 are used as LLM context. Returning users get a context-aware greeting.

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
5. If you want a task-specific benchmark, enable the local recording checkbox for your own voice. Speak 10–30 varied utterances; `benchmark_prompts.tsv` contains 30 original examples. Each completed voice turn saves its exact endpointed PCM and a manifest row. Capture is off by default, ends with the call, and is never uploaded by this recording feature. Do not record others without permission.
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
