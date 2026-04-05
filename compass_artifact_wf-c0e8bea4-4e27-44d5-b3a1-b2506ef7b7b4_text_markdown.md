# Building a real-time meeting assistant with open-source speaker diarization

**The most effective open-source stack for a real-time meeting assistant combines Diart (streaming diarization on pyannote models) with faster-whisper for ASR, ECAPA-TDNN or TitaNet embeddings for speaker identification, and Gemini/Claude APIs for meeting intelligence.** This architecture can achieve sub-2-second latency, **~17% Diarization Error Rate** on meeting audio, and reliable speaker identification with as little as 10–30 seconds of enrolled audio per person. The ecosystem matured significantly through 2025, with pyannote-audio reaching v4.0, NeMo shipping a streaming Sortformer diarizer, and WhisperX surpassing 20k GitHub stars. Below is a deep technical guide to each component, with specific models, benchmarks, and implementation paths.

---

## The three diarization frameworks that matter

The open-source speaker diarization landscape in 2026 is dominated by three actively maintained frameworks, each with distinct strengths.

**pyannote-audio** (v4.0.4, MIT license, ~6k GitHub stars) offers the best balance of accuracy, ease of use, and community adoption. Its pipeline chains neural segmentation (PyanNet), speaker embeddings (WeSpeaker), and VBx clustering into a modular cascade. The `community-1` model (CC-BY-4.0) achieves **17.0% DER on AMI** and **11.2% on VoxConverse** under strict fully automatic evaluation with no collar. A three-line Python API makes it the easiest to prototype with — load the pipeline, point at an audio file, iterate over speaker turns. Its major limitation is that it operates in batch mode only; for streaming, you need the companion library Diart (discussed below). The premium `precision-2` model from pyannoteAI pushes DER to **12.9% on AMI** but requires a commercial license.

**NVIDIA NeMo** (Apache 2.0, ~12k stars) provides the most production-oriented stack, with two diarization pathways. The cascaded pipeline chains MarbleNet (VAD) → TitaNet (embeddings at 5 time scales) → MSDD neural diarizer for high accuracy. The newer **Sortformer** (123M params) is an end-to-end transformer that resolves the speaker permutation problem through arrival-time sorting. Critically, NeMo ships a **Streaming Sortformer** (`nvidia/diar_streaming_sortformer_4spk-v2`) — the only major framework offering native streaming diarization out of the box. The trade-off: it caps at **4 speakers** and uses a CC-BY-NC-4.0 license. In benchmarks, NeMo achieved the fastest real-time factor (RTF=214.3x) among all evaluated systems.

**SpeechBrain** (Apache 2.0, ~9k stars) excels as a speaker embedding toolkit rather than a turnkey diarization system. Its ECAPA-TDNN implementation achieves **0.69% EER on VoxCeleb1**, making it the most downloaded speaker verification model on HuggingFace (1.87M+ monthly downloads). Diarization requires assembling a recipe (VAD + embeddings + spectral clustering), which is more involved than pyannote's one-liner. SpeechBrain has no streaming diarization support, but its embeddings power many other systems.

| Framework | DER (AMI IHM) | Streaming | Overlap Handling | License | Ease of Use |
|-----------|--------------|-----------|------------------|---------|-------------|
| pyannote community-1 | 17.0% | Via Diart | Yes | CC-BY-4.0 | ★★★★★ |
| NeMo Sortformer | ~11–15% | Native | Yes | CC-BY-NC-4.0 | ★★★ |
| SpeechBrain | ~18%+ | No | No | Apache 2.0 | ★★★ |

---

## Voice embeddings determine speaker identification quality

Speaker identification — mapping anonymous diarization labels ("SPEAKER_00") to real names ("Alice") — hinges on voice embedding quality. The enrollment process is straightforward: record 10–30 seconds of each speaker's voice, extract embeddings with a pretrained model, average them, and store the resulting vector. At runtime, compare each diarized segment's embedding against enrolled profiles using cosine similarity.

**ECAPA-TDNN** remains the workhorse. SpeechBrain's pretrained model (`speechbrain/spkrec-ecapa-voxceleb`) produces **192-dimensional embeddings** at 0.80% EER on VoxCeleb1. It works reliably with utterances as short as 2–3 seconds and is the most broadly supported model across all frameworks. For meetings specifically, one comparative study found ECAPA-TDNN achieved the best EER (1.71%) on short utterances, outperforming even WavLM-based approaches that weren't fine-tuned.

**TitaNet-L** (NVIDIA, `nvidia/speakerverification_en_titanet_large`) edges ahead at **0.66% EER** with 23M parameters and 192-dim embeddings. It integrates natively with NeMo's diarization pipeline and was trained on a massive 4.8M utterance dataset spanning VoxCeleb, Fisher, Switchboard, and SRE corpora. TitaNet is the recommended choice if you're already in the NeMo ecosystem.

**CAM++** deserves attention as a lightweight dark horse: just **7.2M parameters** yet achieving **0.65% EER** — better than both ECAPA-TDNN and TitaNet with fewer parameters and faster inference. Available through WeSpeaker and the 3D-Speaker toolkit on ModelScope.

For absolute maximum accuracy regardless of compute cost, **WavLM Large fine-tuned with an ECAPA-TDNN head** achieves a remarkable **0.383% EER**, but at 300M+ parameters it's impractical for real-time use. The practical sweet spot for a meeting assistant is ECAPA-TDNN (simplest, broadest support) or TitaNet (slightly more accurate, NeMo-native).

**Speaker enrollment best practices**: Cosine similarity works as well as PLDA for modern large-margin-trained embeddings — no need for the complexity of PLDA backends. Use a threshold of **0.65–0.75** (tune on your environment). For unknown speakers, fall back to generic diarization labels and optionally auto-enroll recurring unknowns. Enrollment from existing meeting recordings works well: run diarization first, extract per-speaker segments longer than 1.5 seconds, exclude overlapping regions, and average embeddings per speaker cluster.

---

## Streaming diarization with Diart makes real-time viable

The critical technical challenge is real-time operation. pyannote and SpeechBrain are batch-only; NeMo's Streaming Sortformer handles only 4 speakers. **Diart** (`juanmc2005/diart`, MIT license, ~2k stars) fills this gap as the purpose-built streaming diarization library, published in the Journal of Open Source Software in 2024.

Diart wraps pyannote's segmentation and embedding models in an incremental clustering algorithm powered by RxPY reactive streams. It processes audio in a configurable sliding window (default: **5s window, 500ms step**), giving latency as low as **500ms**. Overlap-aware pooling gives less weight to frames with simultaneous speakers, and cannot-link constraints from segmentation prevent wrongful speaker merging. In the Ego4D Audio-only Diarization Challenge, Diart actually outperformed the offline baseline.

The library supports direct microphone input out of the box:

```python
from diart import SpeakerDiarization
from diart.sources import MicrophoneAudioSource
from diart.inference import StreamingInference

pipeline = SpeakerDiarization()
mic = MicrophoneAudioSource()
inference = StreamingInference(pipeline, mic, do_plot=True)
prediction = inference()
```

Or via CLI: `diart.stream microphone --latency=2 --tau=0.555`. Key hyperparameters to tune for your meeting environment: `tau_active` (speech probability threshold), `rho_update` (self-improvement rate), and `delta_new` (new speaker detection threshold). The author provides a well-documented blog post combining Diart + Whisper for real-time speaker-colored transcription using RxPY stream merging.

For the NeMo path, the **Streaming Sortformer** processes chunks as small as 0.32s using an Arrival-Order Speaker Cache. It's the fastest option (RTF=214.3x) and integrates with NVIDIA Riva for production deployment, but the 4-speaker ceiling and non-commercial license are hard constraints.

---

## ASR integration options from batch to streaming

**WhisperX** (`m-bain/whisperX`, BSD-2-Clause, 20.1k stars, v3.8.4) is the gold standard for batch transcription with diarization. Its four-stage pipeline — Silero VAD preprocessing → batched faster-whisper transcription → wav2vec2 forced alignment → pyannote diarization — produces **word-level speaker-attributed transcripts**. It runs at 70x real-time on GPU with <8GB VRAM for large-v2. The key innovation is forced alignment via wav2vec2 phoneme models, producing far more accurate word timestamps than vanilla Whisper. Limitation: WhisperX is purely offline and treats each call as an independent session with no cross-chunk speaker consistency.

**faster-whisper** (`SYSTRAN/faster-whisper`, 21.7k stars) provides the ASR backbone for most pipelines. CTranslate2 quantization delivers **4x speedup** over OpenAI Whisper at equivalent accuracy, with INT8 support on CPU and GPU. It has no built-in diarization but pairs cleanly with any diarization system.

For combining ASR with diarization, two architectural approaches exist. **Approach A (transcribe-first)**: run Whisper on full audio, run diarization separately, merge by timestamp overlap. WhisperX follows this pattern. **Approach B (diarize-first)**: segment audio by speaker, transcribe each segment independently. Simpler alignment but lower ASR accuracy due to lost context. Approach A generally produces better results.

For true streaming ASR, consider **WhisperLiveKit** (`QuentinFuxa/WhisperLiveKit`) — the most complete streaming solution, combining SimulStreaming ASR with Streaming Sortformer diarization and support for 200-language simultaneous translation. Also notable: **whisper_streaming** (`ufal/whisper_streaming`) uses a local agreement policy for adaptive-latency real-time transcription with faster-whisper as backend.

A practical near-real-time approach that avoids the complexity of true streaming: accumulate audio in a **30–60 second rolling buffer** with 50% overlap, run faster-whisper + pyannote on each window, and use embedding cosine similarity to maintain speaker identity across windows. This achieves 2–5 second effective latency with much simpler engineering.

---

## Fine-tuning on your meetings requires surprisingly little data

Domain adaptation is critical — a diarization model trained on broadcast news will perform poorly on your conference room acoustics. The good news: **as little as 2 hours of labeled meeting data** can dramatically improve performance. One study on domain adaptation found DER dropped from **53.47% to 34%** with just 2 hours of in-domain synthetic data, and continued improving with 25 hours.

The **HuggingFace Diarizers library** (`huggingface/diarizers`) is the easiest path to fine-tuning pyannote's segmentation model. It requires approximately 10 hours of labeled data and takes about 5 minutes of GPU compute. The fine-tuned model plugs directly back into the pyannote pipeline:

```python
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
model = segmentation_model.to_pyannote_model()
pipeline._segmentation.model = model.to(device)
```

Training data uses **RTTM format** (Rich Transcription Time Marked), the universal standard:
```
SPEAKER meeting1 1 3.168 0.800 <NA> <NA> Alice <NA> <NA>
SPEAKER meeting1 1 5.463 0.640 <NA> <NA> Bob <NA> <NA>
```

The recommended semi-automated annotation workflow: (1) run pyannote batch diarization on recorded meetings to get initial RTTM, (2) import into **ELAN** (free annotation tool from Max Planck Institute, with a `pyannote-audio-elan` plugin), (3) manually correct errors and assign real speaker names, (4) export corrected RTTM + UEM files for training. Expect roughly 2 hours of annotation per 10 minutes of audio for detailed speaker-level labels.

For speaker embedding fine-tuning, SpeechBrain provides full training recipes (`train_ecapa_tdnn.py`) using JSON manifests with audio filepath, duration, and speaker label fields. NeMo similarly supports TitaNet fine-tuning via `EncDecSpeakerLabelModel`. Both require per-speaker audio segments — extractable from your corrected diarization output.

---

## Existing open-source meeting assistant projects to build on

Several projects already combine diarization + ASR + LLM, providing useful reference architectures:

- **Meetily** (`Zackriya-Solutions/meetily`, ~7k stars) — A Tauri desktop app with Whisper.cpp/Parakeet ASR, Ollama/Claude/OpenAI LLM backends, and real-time audio capture. Speaker diarization is listed as "coming soon" but the audio capture and LLM integration architecture is production-ready.

- **fltman/transcriber** — The most complete full-stack implementation: React frontend, FastAPI + Celery backend, whisper.cpp ASR, pyannote diarization, **SpeechBrain ECAPA-TDNN for speaker name matching**, Ollama/OpenRouter LLM, PostgreSQL + Redis. Supports upload, live transcription via WebSocket, speaker rename/merge, and 7 export formats.

- **Meminto** (`FlorianSchepers/Meminto`) — Clean, minimal pipeline: pyannote → Whisper → configurable LLM endpoint. Good reference for the simplest possible architecture.

- **WhisperLiveKit** (`QuentinFuxa/WhisperLiveKit`) — Ultra-low-latency streaming with SimulStreaming ASR + Streaming Sortformer diarization. The most advanced real-time implementation available.

- **speechlib** (`Navodplayer1/speechlib`) — Diarize-first approach with faster-whisper, supports voice folders for speaker recognition by name.

---

## Recommended implementation roadmap

For a GPU-equipped machine targeting real-time meeting assistance with Gemini/Claude integration, the optimal build path unfolds in three phases.

**Phase 1 — Batch prototype (1–2 weeks)**: Install WhisperX, which bundles faster-whisper + pyannote + wav2vec2 alignment in a single package. Process recorded meetings to produce word-level, speaker-labeled transcripts. Build the speaker enrollment database using ECAPA-TDNN embeddings from SpeechBrain. Feed diarized transcripts to Gemini API with structured prompts for summaries, action items, and decisions. This validates the full pipeline before adding real-time complexity.

**Phase 2 — Near-real-time streaming (2–4 weeks)**: Replace batch processing with Diart for streaming diarization from microphone input. Use faster-whisper with a rolling buffer (30–60s windows, 50% overlap) for near-real-time ASR. Merge diarization and transcription streams using timestamp alignment. Add speaker identification by comparing per-segment ECAPA-TDNN embeddings against enrolled profiles via cosine similarity (threshold ~0.7). Send incremental diarized transcript deltas to the LLM API every 30–60 seconds using a progressive summarization pattern.

**Phase 3 — Domain adaptation (ongoing)**: Use the semi-automated annotation workflow (pyannote → ELAN correction → RTTM export) to create 10+ hours of labeled meeting data from your environment. Fine-tune the pyannote segmentation model using HuggingFace Diarizers. Auto-enroll recurring unknown speakers. Tune Diart hyperparameters (`tau`, `rho`, `delta`) for your specific meeting room acoustics.

For audio capture, use `sounddevice` for microphone input (16kHz mono PCM). To capture meeting platform audio (Zoom, Meet, Teams), use BlackHole on macOS, PulseAudio/PipeWire monitor sources on Linux, or WASAPI loopback on Windows. A common gotcha: the `onnxruntime` vs `onnxruntime-gpu` conflict between faster-whisper and pyannote 3.0+ — resolve by force-reinstalling `onnxruntime-gpu`. Total GPU VRAM requirement: approximately **8–10 GB** for faster-whisper large-v3 + pyannote + ECAPA-TDNN running concurrently.

## Conclusion

The open-source meeting assistant ecosystem has reached a practical inflection point. **pyannote-audio + Diart + faster-whisper + ECAPA-TDNN** forms the most flexible, well-documented stack, with the broadest community support and permissive licensing. NeMo's Streaming Sortformer is the technically superior streaming solution but carries a 4-speaker limit and non-commercial license. The critical insight for implementation: start with WhisperX batch processing to validate your pipeline end-to-end, then incrementally add streaming. Domain adaptation with even 2 hours of labeled meeting data yields dramatic accuracy improvements — prioritize this over model architecture choices. The voice embedding models (ECAPA-TDNN at 0.80% EER, TitaNet at 0.66%) are already accurate enough that speaker identification reliability depends more on enrollment quality (10–30s clean audio per speaker) and threshold tuning than on model selection.