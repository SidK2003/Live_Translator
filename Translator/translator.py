"""Sarvam-Translate wrapper for English -> Hindi/Telugu with text-only INT4 loading."""

import gc
import json
import os
import time
from pathlib import Path

# Keep Hugging Face model downloads inside this project folder.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_CACHE = PROJECT_DIR / "model_cache"

os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(MODEL_CACHE / "hub"))
os.environ.setdefault("HF_ASSETS_CACHE", str(MODEL_CACHE / "assets"))
os.environ.setdefault("HF_XET_CACHE", str(MODEL_CACHE / "xet"))
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import (
    AutoTokenizer,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    GenerationConfig,
)

from quantize import quantize_linear_layers


def _resolve_model_dir(model_id: str) -> Path:
    hub_dir = MODEL_CACHE / "hub"
    repo_dir = hub_dir / f"models--{model_id.replace('/', '--')}"
    refs_main = repo_dir / "refs" / "main"
    if refs_main.is_file():
        rev = refs_main.read_text(encoding="utf-8").strip()
        snap = repo_dir / "snapshots" / rev
        if (snap / "config.json").is_file():
            return snap

    snapshots_dir = repo_dir / "snapshots"
    if snapshots_dir.is_dir():
        for snap in snapshots_dir.iterdir():
            if (snap / "config.json").is_file():
                return snap

    return Path(
        snapshot_download(
            repo_id=model_id,
            cache_dir=str(hub_dir),
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.jinja",
                "*.model",
            ],
        )
    )


def _load_text_only_gemma3(model_dir: Path) -> Gemma3ForCausalLM:
    """Load only language_model.* weights into Gemma3ForCausalLM, skipping vision."""
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg_dict = dict(cfg_dict["text_config"])
    if "eos_token_id" in cfg_dict:
        text_cfg_dict["eos_token_id"] = cfg_dict["eos_token_id"]
    text_cfg = Gemma3TextConfig(**text_cfg_dict)

    with torch.device("meta"):
        model = Gemma3ForCausalLM(text_cfg)

    index_file = model_dir / "model.safetensors.index.json"
    if index_file.is_file():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        shard_keys: dict[str, list[tuple[str, str]]] = {}
        for k, fname in idx["weight_map"].items():
            if k.startswith("language_model."):
                shard_keys.setdefault(fname, []).append((k, k[len("language_model.") :]))
    else:
        shard_keys = {}
        with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as st:
            for k in st.keys():
                if k.startswith("language_model."):
                    shard_keys.setdefault("model.safetensors", []).append(
                        (k, k[len("language_model.") :])
                    )

    state_dict = {}
    for fname, pairs in shard_keys.items():
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as st:
            for orig_k, new_k in pairs:
                state_dict[new_k] = st.get_tensor(orig_k)

    if "lm_head.weight" not in state_dict and "model.embed_tokens.weight" in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    model.load_state_dict(state_dict, strict=True, assign=True)
    model.model.embed_tokens.embed_scale = nn.Buffer(
        torch.tensor(model.model.embed_tokens.scalar_embed_scale),
        persistent=False,
    )
    model.model.rotary_emb = type(model.model.rotary_emb)(model.config, device="cuda")

    gen_cfg_path = model_dir / "generation_config.json"
    if gen_cfg_path.is_file():
        model.generation_config = GenerationConfig.from_pretrained(
            str(model_dir), local_files_only=True
        )
    model.eval()
    return model


class SarvamTranslator:
    MODEL_ID = "sarvamai/sarvam-translate"
    SUPPORTED_LANGUAGES = {
        "Assamese",
        "Bengali",
        "Bodo",
        "Dogri",
        "English",
        "Gujarati",
        "Hindi",
        "Kannada",
        "Kashmiri",
        "Konkani",
        "Maithili",
        "Malayalam",
        "Manipuri",
        "Marathi",
        "Nepali",
        "Odia",
        "Punjabi",
        "Sanskrit",
        "Santali",
        "Sindhi",
        "Tamil",
        "Telugu",
        "Urdu",
    }

    def __init__(
        self,
        resident: bool = False,
        group_size: int = 128,
        quantization: str = "int4",
    ):
        self.resident = resident
        self.quantization = quantization.strip().lower()
        if self.quantization not in {"int4", "int8", "bf16"}:
            raise ValueError(
                f"Unsupported quantization: {quantization!r}. "
                "Choose 'int4', 'int8', or 'bf16'."
            )

        mode_desc = "CUDA-resident" if resident else "CPU-resident for GPU swap"
        print(
            f"\nLoading Sarvam-Translate "
            f"(text-only {self.quantization.upper()}, {mode_desc})..."
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Sarvam-Translate requires CUDA."
            )

        model_dir = _resolve_model_dir(self.MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self.model = _load_text_only_gemma3(model_dir)

        target_device = "cuda" if self.resident else "cpu"
        if self.quantization in {"int4", "int8"}:
            quantize_linear_layers(
                self.model.model.layers,
                group_size=group_size,
                target_device=target_device,
                mode=self.quantization,
            )

        self.model.to(target_device)
        self.model.tie_weights()
        self.active_device = target_device

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        vram_gb = (
            torch.cuda.memory_allocated() / 1024**3
            if self.resident
            else sum(
                t.numel() * t.element_size()
                for t in list(self.model.parameters()) + list(self.model.buffers())
            )
            / 1024**3
        )
        print(
            f"Sarvam-Translate ready on {target_device.upper()} "
            f"(~{vram_gb:.2f} GB text-only {self.quantization.upper()}, vision tower skipped)!"
        )
        print("Model cache:", MODEL_CACHE)

    def _move_to_cuda(self) -> None:
        if self.active_device == "cuda":
            return
        start = time.perf_counter()
        self.model.to("cuda")
        self.model.tie_weights()
        torch.cuda.synchronize()
        self.active_device = "cuda"
        print(f"[SWAP] Sarvam-Translate -> CUDA in {time.perf_counter() - start:.2f}s")

    def _move_to_cpu(self) -> None:
        if self.resident or self.active_device == "cpu":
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

        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty string.")

        normalized_language = language.strip().title()
        if normalized_language not in self.SUPPORTED_LANGUAGES:
            print(
                f"[WARNING] {normalized_language!r} is outside Sarvam-Translate's "
                "22 Indian languages + English; trying anyway."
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

            max_tokens = min(1024, max(128, len(english_text.strip()) * 4))
            print("\n[TRANSLATION] Generating on CUDA...")
            gen_start = time.perf_counter()
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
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
