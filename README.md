# Live Translator

A local push-to-talk speech-to-speech translator that converts **English speech** into **Hindi** or **Telugu** text and synthesized speech, using sequential CPU↔CUDA model swapping to stay within 12 GB VRAM.

## Pipeline

1. **Audio Capture** (`Translator/push_to_talk.py`): Captures 16 kHz mono microphone audio while `SPACE` is held (`ESC` exits).
2. **Speech-to-Text** (`Translator/main.py`): Transcribes English audio on CPU using `faster-whisper` (`small.en`, `int8`).
3. **Translation** (`Translator/translator.py`): Translates English text to Hindi or Telugu using `sarvamai/sarvam-translate` (`bfloat16`), kept in CPU RAM and swapped to CUDA during inference.
4. **Text-to-Speech** (`Translator/tts.py`): Synthesizes Hindi (`Amit`) or Telugu (`Vamsi`) speech using `bodhan-ai/indic-speak` (LM + SNAC + Vocos), swapped to CUDA during synthesis and saved as `.wav` files in `Translator/audio_output/`.

## Requirements

- Windows with Python 3.11
- NVIDIA GPU with CUDA support (required by `SarvamTranslator` and `TTS_DEVICE = "cuda"`)
- Hugging Face account with accepted access terms for the gated [`bodhan-ai/indic-speak`](https://huggingface.co/bodhan-ai/indic-speak) repository

## Setup

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Configure local caches and environment variables (optional helper script):

   ```powershell
   .\Translator\activate_project.ps1
   ```

4. Authenticate with Hugging Face (needed for `bodhan-ai/indic-speak`):

   ```powershell
   hf auth login
   ```

   Models will download automatically on first run into `Translator/model_cache/` (excluded from Git).

## Usage

Run the live translator:

```powershell
cd Translator
python main.py
```

- Hold `SPACE` to record English speech, release `SPACE` to transcribe, translate, and synthesize audio.
- Press `ESC` to exit cleanly.
- To switch between `"Telugu"` and `"Hindi"`, update `TARGET_LANGUAGE` in `Translator/main.py`.
- To save `.wav` recordings and `.txt` transcripts, set `SAVE_RECORDINGS_AND_TRANSCRIPTS = True` in `Translator/main.py`.

You can also test modules individually:

```powershell
python translator.py
python tts.py --language Telugu
```
