"""English speech -> Hindi/Telugu text -> streaming speech on CUDA."""

import os
import threading
import time
from pathlib import Path
from queue import Queue

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_CACHE = PROJECT_DIR / "model_cache"
os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(MODEL_CACHE / "hub"))
os.environ.setdefault("HF_ASSETS_CACHE", str(MODEL_CACHE / "assets"))
os.environ.setdefault("HF_XET_CACHE", str(MODEL_CACHE / "xet"))

from faster_whisper import WhisperModel
import numpy as np
import soundfile as sf
import torch

from audio_stream import StreamingAudioPlayer
from push_to_talk import PushToTalk
from translator import SarvamTranslator
from tts import IndicSpeakTTS

# ==================================
# CONFIGURATION
# ==================================

# Change only this value to switch the complete pipeline (e.g., "Marathi", "Hindi", "Telugu", "Tamil", ...).
TARGET_LANGUAGE = "Marathi"
# Optional voice override (None = native default speaker for TARGET_LANGUAGE, e.g., Chinmay/Anagha for Marathi).
TTS_SPEAKER = None

# Set to True to save push-to-talk .wav recordings and .txt transcripts.
SAVE_RECORDINGS_AND_TRANSCRIPTS = False

WHISPER_MODEL = "medium.en"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "float16" if WHISPER_DEVICE == "cuda" else "int8"
WHISPER_BEAM_SIZE = 5
WHISPER_THREADS = 32

# Keep Whisper, Sarvam-Translate, and Indic-Speak resident on CUDA
# simultaneously when VRAM permits; fall back to swap if tight.
RESIDENT_MODELS = True
# Sarvam-Translate precision toggle:
# - "int4" -> ~2.85 GB VRAM (fastest, smallest footprint)
# - "int8" -> ~4.25 GB VRAM (higher precision; still fits on 12 GB GPU with TTS)
# - "bf16" -> ~7.25 GB VRAM (full precision text-only; auto-swaps if VRAM is tight)
SARVAM_QUANTIZATION = "int8"
TTS_DEVICE = "cuda"

# Streaming audio output settings:
# - SEND_AUDIO_TO_DISCORD = True  -> route TTS audio to Virtual Audio Cable for Discord
# - SEND_AUDIO_TO_DISCORD = False -> play TTS audio on your Windows default speaker/headphones
STREAM_AUDIO_PLAYBACK = True
SEND_AUDIO_TO_DISCORD = False
DISCORD_OUTPUT_DEVICE = "Line 1 (Virtual Audio Cable)"
AUDIO_OUTPUT_DEVICE = DISCORD_OUTPUT_DEVICE if SEND_AUDIO_TO_DISCORD else None
# Set to True to save streamed TTS .wav files in audio_output/.
SAVE_AUDIO_OUTPUT = False

RECORDINGS_DIR = PROJECT_DIR / "recordings"
AUDIO_OUTPUT_DIR = PROJECT_DIR / "audio_output"

if SAVE_RECORDINGS_AND_TRANSCRIPTS:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
if SAVE_AUDIO_OUTPUT:
    AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not isinstance(TARGET_LANGUAGE, str) or not TARGET_LANGUAGE.strip():
    raise ValueError("TARGET_LANGUAGE must be a non-empty language name.")
TARGET_LANGUAGE = TARGET_LANGUAGE.strip()


# ==================================
# LOAD SPEECH RECOGNITION MODEL
# ==================================


def load_stt_model():
    print(f"\nLoading faster-whisper ({WHISPER_MODEL} on {WHISPER_DEVICE}, {WHISPER_COMPUTE_TYPE})...")

    kwargs = {
        "device": WHISPER_DEVICE,
        "compute_type": WHISPER_COMPUTE_TYPE,
        "cpu_threads": WHISPER_THREADS,
    }
    try:
        model = WhisperModel(WHISPER_MODEL, local_files_only=True, **kwargs)
    except Exception:
        model = WhisperModel(WHISPER_MODEL, **kwargs)

    print("Whisper loaded successfully!")
    return model


# ==================================
# SPEECH TO TEXT
# ==================================


def transcribe_audio(model, audio_input, save_transcript=False, transcript_path=None):
    print("\n[STT] Transcribing audio...")
    stt_start = time.perf_counter()

    whisper_input = str(audio_input) if isinstance(audio_input, Path) else audio_input
    segments, _info = model.transcribe(
        whisper_input,
        language="en",
        task="transcribe",
        beam_size=WHISPER_BEAM_SIZE,
        vad_filter=True,
    )

    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    stt_elapsed = time.perf_counter() - stt_start
    print(f"[STT] Transcribed in {stt_elapsed:.2f}s")

    if not transcript:
        print("[STT] No speech detected.")
        return ""

    print("\n========== ENGLISH ==========")
    print(transcript)
    print("=============================")

    if save_transcript and transcript_path is not None:
        output_file = Path(transcript_path)
        output_file.write_text(transcript, encoding="utf-8")
        print(f"English transcript saved: {output_file}")

    return transcript


# ==================================
# PROCESS RECORDINGS
# ==================================


def processing_worker(
    audio_queue,
    whisper_model,
    translator,
    tts_model,
    language,
    audio_player=None,
):
    while True:
        item = audio_queue.get()

        try:
            if item is None:
                return

            pipeline_start = time.perf_counter()

            if isinstance(item, dict):
                audio_input = item["audio"]
                stem = item["stem"]
                english_txt_path = None
                translated_txt_path = None
            else:
                filename = Path(item)
                audio_input = filename
                stem = filename.stem
                english_txt_path = filename.with_suffix(".txt")
                translated_txt_path = filename.with_name(
                    f"{stem}_{language.lower()}.txt"
                )

            # Stage 1: English speech -> text (CUDA)
            english_text = transcribe_audio(
                whisper_model,
                audio_input,
                save_transcript=SAVE_RECORDINGS_AND_TRANSCRIPTS,
                transcript_path=english_txt_path,
            )
            if not english_text:
                continue

            # Stage 2: English text -> selected Indian language (CUDA-resident)
            print(f"\n[TRANSLATION] Translating into {language}...")
            translated_text = translator.translate(english_text, language=language)

            if not translated_text:
                print("[TRANSLATION] Empty result. Skipping TTS.")
                continue

            print(f"\n========== {language.upper()} ==========")
            print(translated_text)
            print("=" * (len(language) + 22))

            if SAVE_RECORDINGS_AND_TRANSCRIPTS and translated_txt_path is not None:
                translated_txt_path.write_text(translated_text, encoding="utf-8")
                print(f"Translation saved: {translated_txt_path}")

            # Stage 3: Selected Indian language text -> streaming speech playback
            audio_file = AUDIO_OUTPUT_DIR / f"{stem}_{language.lower()}.wav"
            print(f"\n[TTS] Streaming {language} speech...")
            tts_start = time.perf_counter()
            ttfa = None
            total_samples = 0
            chunks = [] if SAVE_AUDIO_OUTPUT else None
            for chunk in tts_model.synthesize_stream(
                text=translated_text,
                language=language,
                chunk_frames=4,
                context_frames=2,
                speaker=TTS_SPEAKER,
            ):
                if ttfa is None:
                    ttfa = time.perf_counter() - tts_start
                    total_ttfa = time.perf_counter() - pipeline_start
                    print(
                        f"[TTS] First audio chunk in {ttfa:.2f}s "
                        f"(end-to-end TTFA: {total_ttfa:.2f}s)"
                    )
                if audio_player is not None:
                    audio_player.push(chunk)
                total_samples += len(chunk)
                if chunks is not None:
                    chunks.append(chunk)

            tts_gen_elapsed = time.perf_counter() - tts_start
            if total_samples > 0:
                audio_dur = total_samples / 24000.0
                print(
                    f"[TTS] Finished {audio_dur:.2f}s audio in {tts_gen_elapsed:.2f}s"
                )
                if SAVE_AUDIO_OUTPUT and chunks:
                    AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    sf.write(str(audio_file), np.concatenate(chunks), 24000)
                    print(f"[TTS] Speech saved: {audio_file}")
            else:
                print("[TTS] No audio frames generated.")

            print(
                f"[PIPELINE] Total compute time: "
                f"{time.perf_counter() - pipeline_start:.2f}s"
            )
            if audio_player is not None:
                audio_player.wait()

        except Exception as exc:
            print(f"\n[PIPELINE ERROR] {type(exc).__name__}: {exc}")

        finally:
            audio_queue.task_done()


# ==================================
# MAIN APPLICATION
# ==================================


def main():
    audio_player = None
    if STREAM_AUDIO_PLAYBACK:
        try:
            audio_player = StreamingAudioPlayer(
                sample_rate=24000, device=AUDIO_OUTPUT_DEVICE
            )
        except Exception as exc:
            print(f"[AUDIO WARNING] Streaming playback disabled ({type(exc).__name__}: {exc})")

    print("================================")
    print("       LIVE TRANSLATOR")
    print("================================")
    print(f"Target language: {TARGET_LANGUAGE}")
    if TTS_SPEAKER:
        print(f"TTS speaker: {TTS_SPEAKER}")
    print(f"STT device: {WHISPER_DEVICE} ({WHISPER_COMPUTE_TYPE}, beam={WHISPER_BEAM_SIZE})")
    print(f"Translation precision: {SARVAM_QUANTIZATION.upper()} ({'CUDA-resident' if RESIDENT_MODELS else 'sequential swap'})")
    print(f"TTS device: {TTS_DEVICE} ({'CUDA-resident' if RESIDENT_MODELS else 'sequential swap'})")
    if audio_player is not None:
        route = "Discord" if SEND_AUDIO_TO_DISCORD else "Windows default"
        print(
            f"Audio output [{route}]: {audio_player.device_name} "
            f"({audio_player.stream_sample_rate} Hz streaming)"
        )
    print(
        "Save recordings/transcripts: "
        f"{'ON' if SAVE_RECORDINGS_AND_TRANSCRIPTS else 'OFF'}"
    )
    print(f"Save streamed audio: {'ON' if SAVE_AUDIO_OUTPUT else 'OFF'}")

    audio_queue = Queue()

    whisper_model = load_stt_model()
    translator = SarvamTranslator(
        resident=RESIDENT_MODELS, quantization=SARVAM_QUANTIZATION
    )
    try:
        tts_model = IndicSpeakTTS(
            device=TTS_DEVICE, resident=RESIDENT_MODELS, quantize=True
        )
    except torch.OutOfMemoryError:
        print("\n[VRAM] Not enough free VRAM for simultaneous residency; falling back to swap mode.")
        translator.resident = False
        translator._move_to_cpu()
        tts_model = IndicSpeakTTS(device=TTS_DEVICE, resident=False, quantize=True)

    worker = threading.Thread(
        target=processing_worker,
        args=(
            audio_queue,
            whisper_model,
            translator,
            tts_model,
            TARGET_LANGUAGE,
            audio_player,
        ),
        daemon=True,
    )
    worker.start()

    ptt = PushToTalk(
        on_recording_complete=audio_queue.put,
        output_dir=RECORDINGS_DIR,
        save_recordings=SAVE_RECORDINGS_AND_TRANSCRIPTS,
    )

    try:
        print("\nHold SPACE to record. Release SPACE to process. Press ESC to exit.")
        ptt.run()
    finally:
        print("\nWaiting for pending recordings...")
        audio_queue.join()
        audio_queue.put(None)
        worker.join()
        if audio_player is not None:
            audio_player.close()
        print("\nLive Translator stopped.")


if __name__ == "__main__":
    main()
