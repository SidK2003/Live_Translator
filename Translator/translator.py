"""Sarvam-Translate wrapper for English -> Hindi/Telugu with sequential GPU swap."""

import gc
import os
import time
from pathlib import Path

# Keep Hugging Face model downloads inside this project folder.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_CACHE = PROJECT_DIR / "model_cache"

os.environ["HF_HOME"] = str(MODEL_CACHE)
os.environ["HF_HUB_CACHE"] = str(MODEL_CACHE / "hub")
os.environ["HF_ASSETS_CACHE"] = str(MODEL_CACHE / "assets")
os.environ["HF_XET_CACHE"] = str(MODEL_CACHE / "xet")
os.environ["USE_HUB_KERNELS"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class SarvamTranslator:
    MODEL_ID = "sarvamai/sarvam-translate"
    SUPPORTED_LANGUAGES = {"Hindi", "Telugu"}

    def __init__(self):
        print("\nLoading Sarvam-Translate (CPU-resident for GPU swap)...")

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Sarvam-Translate GPU swap requires CUDA."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)

        # Load directly onto CPU without device_map/accelerate hooks so the
        # entire model can be moved cleanly between CPU RAM and CUDA.
        self.model = AutoModelForCausalLM.from_pretrained(
            self.MODEL_ID,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        self.active_device = "cpu"

        print("Model dtype:", self.model.get_input_embeddings().weight.dtype)
        print("Sarvam-Translate loaded on CPU RAM!")
        print("Model cache:", MODEL_CACHE)

    def _move_to_cuda(self) -> None:
        if self.active_device == "cuda":
            return
        start = time.perf_counter()
        self.model.to("cuda")
        torch.cuda.synchronize()
        self.active_device = "cuda"
        print(f"[SWAP] Sarvam-Translate -> CUDA in {time.perf_counter() - start:.2f}s")

    def _move_to_cpu(self) -> None:
        if self.active_device == "cpu":
            return
        start = time.perf_counter()
        self.model.to("cpu")
        self.active_device = "cpu"
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"[SWAP] Sarvam-Translate -> CPU in {time.perf_counter() - start:.2f}s")

    @torch.inference_mode()
    def translate(self, english_text: str, language: str = "Telugu") -> str:
        if not isinstance(english_text, str) or not english_text.strip():
            return ""

        normalized_language = language.strip().title()
        if normalized_language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported target language: {language!r}. "
                "Choose 'Hindi' or 'Telugu'."
            )

        messages = [
            {
                "role": "system",
                "content": f"Translate the text below to {normalized_language}",
            },
            {"role": "user", "content": english_text.strip()},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        try:
            self._move_to_cuda()

            inputs = self.tokenizer(
                [prompt],
                return_tensors="pt",
            ).to("cuda")

            print("\n[TRANSLATION] Generating on CUDA...")
            gen_start = time.perf_counter()
            output = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.01,
                num_return_sequences=1,
            )
            torch.cuda.synchronize()
            print(
                f"[TRANSLATION] Generated in {time.perf_counter() - gen_start:.2f}s"
            )

            input_length = inputs.input_ids.shape[1]
            generated_tokens = output[0][input_length:].cpu()

            raw_output = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=False,
            )
            print("[DEBUG] Generated tokens:", len(generated_tokens))
            print("[DEBUG] Raw output:", repr(raw_output))

            translated_text = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            ).strip()

            if not translated_text:
                print("[WARNING] Model returned an empty translation.")
                print("[DEBUG] Token IDs:", generated_tokens.tolist())

            del inputs, output
            return translated_text
        finally:
            self._move_to_cpu()


# Backwards-compatible name in case another local script imports it.
TeluguTranslator = SarvamTranslator


if __name__ == "__main__":
    translator = SarvamTranslator()
    print("\nType 'exit' to quit.")

    while True:
        text = input("\nEnglish: ")
        if text.lower().strip() == "exit":
            break

        language = (
            input("Target language [Hindi/Telugu, default Telugu]: ").strip()
            or "Telugu"
        )
        result = translator.translate(text, language=language)
        print(f"\n{language.title()}:")
        print(result if result else "[Empty translation]")
