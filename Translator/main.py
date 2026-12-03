"""English speech -> Hindi/Telugu text -> generated speech (sequential GPU swap)."""

import threading
import time
from pathlib import Path
from queue import Queue

from faster_whisper import WhisperModel

from push_to_talk import PushToTalk
from translator import SarvamTranslator
from tts import IndicSpeakTTS

# ==================================
# CONFIGURATION
# ==================================

# Change only this value to switch the complete pipeline.
TARGET_LANGUAGE = "Telugu"  # "Telugu" or "Hindi"

# Set to True to save push-to-talk .wav recordings and .txt transcripts.
SAVE_RECORDINGS_AND_TRANSCRIPTS = False

WHISPER_MODEL = "small.en"
WHISPER_THREADS = 8

# Both Sarvam-Translate and Indic-Speak rest in CPU RAM and swap onto CUDA
# sequentially so each runs at full GPU speed without exceeding 12 GB VRAM.
TTS_DEVICE = "cuda"

PROJECT_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = PROJECT_DIR / "recordings"
AUDIO_OUTPUT_DIR = PROJECT_DIR / "audio_output"

if SAVE_RECORDINGS_AND_TRANSCRIPTS:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if TARGET_LANGUAGE not in {"Hindi", "Telugu"}:
    raise ValueError("TARGET_LANGUAGE must be either 'Hindi' or 'Telugu'.")


# ==================================
# LOAD SPEECH RECOGNITION MODEL
# ==================================


def load_stt_model():
    print("\nLoading faster-whisper...")

    model = WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8",
        cpu_threads=WHISPER_THREADS,
    )

    print("Whisper loaded successfully!")
    return model


# ==================================
# SPEECH TO TEXT
# ==================================


def transcribe_audio(model, audio_input, save_transcript=False, transcript_path=None):
    print("\n[STT] Transcribing audio...")

    whisper_input = str(audio_input) if isinstance(audio_input, Path) else audio_input
    segments, _info = model.transcribe(
        whisper_input,
        language="en",
        task="transcribe",
        beam_size=5,
        vad_filter=True,
    )

    transcript = " ".join(segment.text.strip() for segment in segments).strip()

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


def processing_worker(audio_queue, whisper_model, translator, tts_model, language):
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

            # Stage 1: English speech -> text (CPU)
            english_text = transcribe_audio(
                whisper_model,
                audio_input,
                save_transcript=SAVE_RECORDINGS_AND_TRANSCRIPTS,
                transcript_path=english_txt_path,
            )
            if not english_text:
                continue

            # Stage 2: English text -> selected Indian language (swaps Sarvam onto CUDA)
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

            # Stage 3: Selected Indian language text -> speech (swaps Indic-Speak onto CUDA)
            audio_file = AUDIO_OUTPUT_DIR / f"{stem}_{language.lower()}.wav"
            print(f"\n[TTS] Generating {language} speech...")
            generated_audio = tts_model.synthesize(
                text=translated_text,
                language=language,
                output_path=audio_file,
            )
            print(f"[TTS] Speech ready: {generated_audio}")
            print(
                f"[PIPELINE] Total stage time: "
                f"{time.perf_counter() - pipeline_start:.2f}s"
            )

        except Exception as exc:
            print(f"\n[PIPELINE ERROR] {type(exc).__name__}: {exc}")

        finally:
            audio_queue.task_done()


# ==================================
# MAIN APPLICATION
# ==================================


def main():
    print("================================")
    print("       LIVE TRANSLATOR")
    print("================================")
    print(f"Target language: {TARGET_LANGUAGE}")
    print(f"TTS device: {TTS_DEVICE} (sequential swap)")
    print(
        "Save recordings/transcripts: "
        f"{'ON' if SAVE_RECORDINGS_AND_TRANSCRIPTS else 'OFF'}"
    )

    audio_queue = Queue()

    # Load all models once into CPU RAM; translator and TTS swap onto CUDA on demand.
    whisper_model = load_stt_model()
    translator = SarvamTranslator()
    tts_model = IndicSpeakTTS(device=TTS_DEVICE)

    worker = threading.Thread(
        target=processing_worker,
        args=(audio_queue, whisper_model, translator, tts_model, TARGET_LANGUAGE),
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
        print("\nLive Translator stopped.")


if __name__ == "__main__":
    main()
