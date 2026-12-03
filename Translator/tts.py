"""Indic-Speak text-to-speech module for Hindi and Telugu with sequential GPU swap.

The model uses built-in speaker voices; no reference recording is needed.

Quick tests:
    python tts.py --language Telugu
    python tts.py --language Hindi

Use from another module:
    from tts import IndicSpeakTTS

    tts = IndicSpeakTTS()  # loads into CPU RAM once; swaps to CUDA during synthesize()
    wav_path = tts.synthesize(
        text="నమస్కారం!",
        language="Telugu",
    )
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Union

# Keep downloads and temporary files on the project drive (D: in this setup).
BASE_DIR = Path(__file__).resolve().parent
MODEL_CACHE_DIR = BASE_DIR / "model_cache"
TORCH_CACHE_DIR = BASE_DIR / "torch_cache"
TEMP_DIR = BASE_DIR / "temp"
AUDIO_OUTPUT_DIR = BASE_DIR / "audio_output"

for directory in (MODEL_CACHE_DIR, TORCH_CACHE_DIR, TEMP_DIR, AUDIO_OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# These must be set before importing Hugging Face or PyTorch modules.
os.environ.setdefault("HF_HOME", str(MODEL_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(MODEL_CACHE_DIR / "hub"))
os.environ.setdefault("HF_ASSETS_CACHE", str(MODEL_CACHE_DIR / "assets"))
os.environ.setdefault("HF_XET_CACHE", str(MODEL_CACHE_DIR / "xet"))
os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))
os.environ.setdefault("TEMP", str(TEMP_DIR))
os.environ.setdefault("TMP", str(TEMP_DIR))

MODEL_ID = "bodhan-ai/indic-speak"
SUPPORTED_LANGUAGES = {"Hindi", "Telugu"}
CPU_THREADS = 32

# These are documented built-in speakers for the corresponding languages.
# Keep one fixed voice per language for predictable output.
DEFAULT_SPEAKERS = {
    "Hindi": "Amit",
    "Telugu": "Vamsi",
}

# Download just the files needed for inference, rather than unrelated metadata.
MODEL_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "inference.py",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "token_contract.md",
    "vocos/**",
]


class IndicSpeakTTS:
    """Keep Indic-Speak in CPU RAM and swap to CUDA only during synthesis."""

    def __init__(
        self, device: str = "auto", cpu_threads: int = CPU_THREADS
    ) -> None:
        if device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be 'auto', 'cuda', or 'cpu'.")
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1.")

        try:
            import torch
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependencies. Activate the project environment and run: "
                "python -m pip install snac"
            ) from exc

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but PyTorch cannot access your NVIDIA GPU."
            )

        self.compute_device = (
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        self.device = self.compute_device
        self._active_device = "cpu"

        if self.compute_device == "cpu":
            torch.set_num_threads(cpu_threads)
            print(f"CPU threads for TTS: {torch.get_num_threads()}")

        # Indic-Speak is a gated Hugging Face repository. The user must first
        # accept its model conditions and authenticate with `hf auth login`.
        print(f"Preparing {MODEL_ID} files in {MODEL_CACHE_DIR}...")
        try:
            model_dir = Path(
                snapshot_download(
                    repo_id=MODEL_ID,
                    cache_dir=str(MODEL_CACHE_DIR / "hub"),
                    allow_patterns=MODEL_ALLOW_PATTERNS,
                    token=True,
                )
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not download Indic-Speak. First accept the access "
                "conditions at https://huggingface.co/bodhan-ai/indic-speak, "
                "then run `hf auth login` in this environment and retry. "
                "Check your internet connection as well."
            ) from exc

        inference_file = model_dir / "inference.py"
        if not inference_file.is_file():
            raise FileNotFoundError(
                f"Indic-Speak inference.py was not found in {model_dir}."
            )

        print(
            f"Loading Indic-Speak into CPU RAM "
            f"(inference target: {self.compute_device})..."
        )
        try:
            spec = importlib.util.spec_from_file_location(
                "_indic_speak_inference", inference_file
            )
            if spec is None or spec.loader is None:
                raise ImportError("Could not load Indic-Speak inference.py")

            # inference.py imports the bundled decoder as `from vocos.load ...`.
            # Because we load inference.py by file path, Python does not
            # automatically add its parent directory to sys.path. Add the
            # snapshot root so its bundled `vocos/` package can be discovered.
            model_dir_string = str(model_dir)
            if model_dir_string not in sys.path:
                sys.path.insert(0, model_dir_string)

            inference_module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = inference_module
            spec.loader.exec_module(inference_module)

            # Initialize on CPU so VRAM stays free until synthesize() runs.
            self._tts = inference_module.TTS(
                str(model_dir),
                device="cpu",
            )
            self._build_prompt = inference_module.build_prompt
            self._ids_to_codes = inference_module.ids_to_codes
        except Exception as exc:
            raise RuntimeError(
                "Indic-Speak files were downloaded, but model initialization "
                "failed. Check the complete traceback above for a missing "
                "Python dependency or decoder-loading error."
            ) from exc

        self._torch = torch
        print("Indic-Speak is ready in CPU RAM.")

    def _move_models(self, target_device: str) -> None:
        if self._active_device == target_device:
            return

        start = time.perf_counter()
        self._tts.lm.to(target_device)
        self._tts.snac.to(target_device)
        self._tts.vocos.to(target_device)
        self._tts.device = target_device
        self._active_device = target_device

        if target_device == "cpu":
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
                self._torch.cuda.synchronize()
            print(f"[SWAP] Indic-Speak -> CPU in {time.perf_counter() - start:.2f}s")
        else:
            self._torch.cuda.synchronize()
            print(f"[SWAP] Indic-Speak -> CUDA in {time.perf_counter() - start:.2f}s")

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """Generate a WAV file from Hindi or Telugu text."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        normalized_language = language.strip().title()
        if normalized_language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language: {language!r}. Choose Hindi or Telugu."
            )

        if output_path is None:
            import datetime

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = (
                AUDIO_OUTPUT_DIR / f"{normalized_language.lower()}_{timestamp}.wav"
            )
        else:
            output_file = Path(output_path)
            if not output_file.is_absolute():
                output_file = BASE_DIR / output_file

        output_file.parent.mkdir(parents=True, exist_ok=True)
        speaker = DEFAULT_SPEAKERS[normalized_language]

        print(
            f"Generating {normalized_language} speech "
            f"with the {speaker} voice on {self.compute_device}..."
        )
        try:
            if self.compute_device == "cuda":
                self._move_models("cuda")

            clean_text = text.strip()
            max_tokens = min(2520, max(450, len(clean_text) * 14))
            prompt = self._build_prompt(self._tts.tok, clean_text, speaker)
            ids = self._torch.tensor([prompt], device=self._tts.device)

            synth_start = time.perf_counter()
            with self._torch.inference_mode():
                gen = self._tts.lm.generate(
                    input_ids=ids,
                    attention_mask=self._torch.ones_like(ids),
                    max_new_tokens=max_tokens,
                    eos_token_id=[self._tts._eos, self._tts.tok.eos_token_id],
                    pad_token_id=self._tts.tok.eos_token_id,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                )

                new_ids = gen[0].tolist()[len(prompt) :]
                if len(new_ids) >= max_tokens:
                    warnings.warn(
                        f"generation hit max_new_tokens ({max_tokens}) without "
                        "emitting <|end_of_speech|> — audio may be truncated",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                codes = self._ids_to_codes(
                    new_ids, self._tts._base, self._tts.device
                )
                z_q = self._tts.snac.quantizer.from_codes(codes)
                wav = self._tts.vocos(z_q.float())
                audio = wav[0, 0].clamp(-1, 1).float().cpu().numpy()
                del ids, gen, codes, z_q, wav

            if self.compute_device == "cuda":
                self._torch.cuda.synchronize()
            elapsed = time.perf_counter() - synth_start
            print(
                f"[TTS] Synthesized {len(new_ids)} tokens in {elapsed:.2f}s "
                f"({len(new_ids) / max(elapsed, 1e-6):.1f} tok/s)"
            )
            self._tts.save(str(output_file), audio)
        except Exception as exc:
            raise RuntimeError(
                "Speech generation failed. Check the input text and available "
                "GPU memory. The model supports Hindi and Telugu in native script."
            ) from exc
        finally:
            if self.compute_device == "cuda":
                self._move_models("cpu")

        print(f"Audio saved: {output_file}")
        return output_file


def _run_test(language: str) -> None:
    test_texts = {
        "Hindi": "नमस्ते! यह मेरे लाइव ट्रांसलेटर का परीक्षण है।",
        "Telugu": "నమస్కారం! ఇది నా లైవ్ ట్రాన్స్‌లేటర్ పరీక్ష.",
    }

    tts = IndicSpeakTTS()
    tts.synthesize(
        text=test_texts[language],
        language=language,
        output_path=AUDIO_OUTPUT_DIR / f"indic_speak_test_{language.lower()}.wav",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test Indic-Speak Hindi/Telugu text-to-speech"
    )
    parser.add_argument(
        "--language",
        choices=sorted(SUPPORTED_LANGUAGES),
        default="Telugu",
        help="Language for the sample speech (default: Telugu).",
    )
    args = parser.parse_args()
    _run_test(args.language)
