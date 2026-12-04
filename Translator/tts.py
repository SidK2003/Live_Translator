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
from typing import Iterator, Optional, Union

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
CPU_THREADS = 32
FALLBACK_SPEAKER = "Amit"

# Official built-in speaker defaults per language from bodhan-ai/indic-speak.
DEFAULT_SPEAKERS = {
    "Assamese": "Ankur",
    "Bengali": "Sourav",
    "Bhili": "Govind",
    "Bodo": "Sansuma",
    "Dogri": "Sham",
    "English": "Amit",
    "Gujarati": "Parth",
    "Hindi": "Amit",
    "Kannada": "Adarsh",
    "Kashmiri": "Ishfaq",
    "Konkani": "Sandeep",
    "Maithili": "Madhukar",
    "Malayalam": "Kiran",
    "Manipuri": "Chaoba",
    "Marathi": "Chinmay",
    "Nepali": "Sagar",
    "Odia": "Akash",
    "Punjabi": "Manpreet",
    "Sanskrit": "Aryaman",
    "Santali": "Sibu",
    "Sindhi": "Rano",
    "Tamil": "Arun",
    "Telugu": "Vamsi",
    "Urdu": "Zaid",
}
SUPPORTED_LANGUAGES = set(DEFAULT_SPEAKERS)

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


class _CudaGraphLlamaRunner:
    """Static-KV CUDA Graph decoder with dual sequence-length views for LlamaForCausalLM."""

    def __init__(
        self,
        lm,
        short_len: int = 768,
        max_seq_len: int = 2600,
        temperature: float = 0.6,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self._torch = torch
        self._F = F
        self.lm = lm
        self.cfg = lm.config
        self.n_layers = self.cfg.num_hidden_layers
        self.n_heads = self.cfg.num_attention_heads
        self.n_kv = self.cfg.num_key_value_heads
        self.n_groups = self.n_heads // self.n_kv
        self.head_dim = self.cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.short_len = short_len
        self.max_seq_len = max_seq_len
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.repetition_penalty = repetition_penalty

        # Shared static KV cache buffers (~300 MB total for 2600 tokens).
        self.k_cache = torch.zeros(
            (self.n_layers, 1, self.n_kv, max_seq_len, self.head_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        self.v_cache = torch.zeros_like(self.k_cache)

        pos_all = torch.arange(max_seq_len, device="cuda").unsqueeze(0)
        dummy_x = torch.empty(
            (1, 1, self.cfg.hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        cos_all, sin_all = lm.model.rotary_emb(dummy_x, pos_all)
        self.cos_table = cos_all.squeeze(0).contiguous()
        self.sin_table = sin_all.squeeze(0).contiguous()

        self.cur_tok = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.cur_pos = torch.zeros((1,), dtype=torch.long, device="cuda")
        self.seq_range = torch.arange(max_seq_len, device="cuda")
        self.seen_mask = torch.zeros(
            (self.cfg.vocab_size,), dtype=torch.bool, device="cuda"
        )
        self.top_vals = torch.zeros((self.top_k,), dtype=torch.float32, device="cuda")
        self.top_idx = torch.zeros((self.top_k,), dtype=torch.long, device="cuda")

        self._graphs = {
            short_len: self._capture_graph(short_len),
            max_seq_len: self._capture_graph(max_seq_len),
        }

    @staticmethod
    def _rot_half(x):
        import torch

        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _decode_step(self, seq_cap: int) -> None:
        torch = self._torch
        F = self._F
        h = self.lm.model.embed_tokens(self.cur_tok)
        cos = self.cos_table[self.cur_pos].unsqueeze(1).unsqueeze(1)
        sin = self.sin_table[self.cur_pos].unsqueeze(1).unsqueeze(1)
        attn_mask = (
            torch.where(self.seq_range[:seq_cap] <= self.cur_pos, 0.0, -1e9)
            .to(torch.bfloat16)
            .view(1, 1, 1, seq_cap)
        )

        for i, layer in enumerate(self.lm.model.layers):
            res = h
            x = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_proj(x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(x).view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)
            v = attn.v_proj(x).view(1, 1, self.n_kv, self.head_dim).transpose(1, 2)

            q = (q * cos) + (self._rot_half(q) * sin)
            k = (k * cos) + (self._rot_half(k) * sin)

            self.k_cache[i].index_copy_(2, self.cur_pos, k)
            self.v_cache[i].index_copy_(2, self.cur_pos, v)

            k_view = self.k_cache[i, :, :, :seq_cap, :]
            v_view = self.v_cache[i, :, :, :seq_cap, :]
            qg = q.view(1, self.n_kv, self.n_groups, self.head_dim)
            scores = torch.matmul(qg, k_view.transpose(-1, -2)) * self.scale + attn_mask
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(torch.bfloat16)
            ao = torch.matmul(probs, v_view).view(1, 1, self.n_heads * self.head_dim)
            h = res + attn.o_proj(ao)

            res = h
            x = layer.post_attention_layernorm(h)
            h = res + layer.mlp(x)

        h = self.lm.model.norm(h)
        scores = self.lm.lm_head(h[:, -1, :])[0].float()
        if self.repetition_penalty != 1.0:
            pen = torch.where(
                scores < 0,
                scores * self.repetition_penalty,
                scores / self.repetition_penalty,
            )
            scores = torch.where(self.seen_mask, pen, scores)
        scores = scores / self.temperature
        vals, idx = torch.topk(scores, self.top_k)
        self.top_vals.copy_(vals)
        self.top_idx.copy_(idx)

    def _capture_graph(self, seq_cap: int):
        torch = self._torch
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._decode_step(seq_cap)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._decode_step(seq_cap)
        return graph

    def _sample_from_topk(self, vals, idx) -> int:
        torch = self._torch
        F = self._F
        probs = F.softmax(vals, dim=-1)
        if self.top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            probs = probs.masked_fill((cum - probs) > self.top_p, 0.0)
            probs = probs / probs.sum()
        return int(idx[torch.multinomial(probs, 1)[0]].item())

    def _prefill(self, input_ids) -> int:
        torch = self._torch
        F = self._F
        seq_len = input_ids.shape[1]
        self.seen_mask.zero_()
        self.seen_mask[input_ids[0]] = True

        h = self.lm.model.embed_tokens(input_ids)
        pos = torch.arange(seq_len, device="cuda")
        cos = self.cos_table[pos].unsqueeze(0).unsqueeze(1)
        sin = self.sin_table[pos].unsqueeze(0).unsqueeze(1)

        for i, layer in enumerate(self.lm.model.layers):
            res = h
            x = layer.input_layernorm(h)
            attn = layer.self_attn
            q = attn.q_proj(x).view(1, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(x).view(1, seq_len, self.n_kv, self.head_dim).transpose(1, 2)
            v = attn.v_proj(x).view(1, seq_len, self.n_kv, self.head_dim).transpose(1, 2)

            q = (q * cos) + (self._rot_half(q) * sin)
            k = (k * cos) + (self._rot_half(k) * sin)

            self.k_cache[i, :, :, :seq_len, :].copy_(k)
            self.v_cache[i, :, :, :seq_len, :].copy_(v)

            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ao = ao.transpose(1, 2).contiguous().view(1, seq_len, self.n_heads * self.head_dim)
            h = res + attn.o_proj(ao)

            res = h
            x = layer.post_attention_layernorm(h)
            h = res + layer.mlp(x)

        h = self.lm.model.norm(h)
        scores = self.lm.lm_head(h[:, -1, :])[0].float()
        if self.repetition_penalty != 1.0:
            pen = torch.where(
                scores < 0,
                scores * self.repetition_penalty,
                scores / self.repetition_penalty,
            )
            scores = torch.where(self.seen_mask, pen, scores)
        scores = scores / self.temperature
        vals, idx = torch.topk(scores, self.top_k)
        tok = self._sample_from_topk(vals, idx)
        self.seen_mask[tok] = True
        return tok

    def iter_generate(
        self,
        prompt_ids: list[int],
        eos_ids: tuple[int, ...],
        max_new_tokens: int = 2520,
    ) -> Iterator[int]:
        torch = self._torch
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        pos = len(prompt_ids)
        tok_id = self._prefill(inp)
        yield tok_id

        eos_set = set(eos_ids)
        generated = 1
        while (
            tok_id not in eos_set
            and generated < max_new_tokens
            and pos < self.max_seq_len
        ):
            graph = (
                self._graphs[self.short_len]
                if pos < self.short_len
                else self._graphs[self.max_seq_len]
            )
            self.cur_tok[0, 0] = tok_id
            self.cur_pos[0] = pos
            graph.replay()
            tok_id = self._sample_from_topk(self.top_vals, self.top_idx)
            self.seen_mask[tok_id] = True
            yield tok_id
            pos += 1
            generated += 1


class IndicSpeakTTS:
    """Load Indic-Speak once and keep on CUDA (resident) or swap from CPU."""

    def __init__(
        self,
        device: str = "auto",
        cpu_threads: int = CPU_THREADS,
        resident: bool = False,
        quantize: bool = True,
        group_size: int = 64,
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
        self.resident = resident and self.compute_device == "cuda"
        self.quantize = quantize and self.compute_device == "cuda"
        self._active_device = "cuda" if self.resident else "cpu"
        self._fast_runner: Optional[_CudaGraphLlamaRunner] = None

        if self.compute_device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            torch.set_num_threads(cpu_threads)
            print(f"CPU threads for TTS: {torch.get_num_threads()}")

        # Indic-Speak is a gated Hugging Face repository. The user must first
        # accept its model conditions and authenticate with `hf auth login`.
        print(f"Preparing {MODEL_ID} files in {MODEL_CACHE_DIR}...")
        model_dir = self._resolve_snapshot(snapshot_download)

        inference_file = model_dir / "inference.py"
        if not inference_file.is_file():
            raise FileNotFoundError(
                f"Indic-Speak inference.py was not found in {model_dir}."
            )

        # Load onto CPU first when quantizing so peak VRAM never hits the full bf16 size.
        load_device = "cpu" if (not self.resident or self.quantize) else "cuda"
        mode_desc = (
            "CUDA-resident INT4"
            if (self.resident and self.quantize)
            else "CUDA-resident"
            if self.resident
            else f"CPU RAM (inference target: {self.compute_device})"
        )
        print(f"Loading Indic-Speak ({mode_desc})...")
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

            snac_cached = self._find_local_snapshot("hubertsiuzdak/snac_24khz") is not None
            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            if snac_cached:
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                self._tts = inference_module.TTS(
                    str(model_dir),
                    device=load_device,
                )
            finally:
                if snac_cached:
                    if prev_offline is None:
                        os.environ.pop("HF_HUB_OFFLINE", None)
                    else:
                        os.environ["HF_HUB_OFFLINE"] = prev_offline

            if self.quantize:
                from quantize import quantize_linear_layers

                target = "cuda" if self.resident else "cpu"
                quantize_linear_layers(
                    self._tts.lm.model.layers,
                    group_size=group_size,
                    target_device=target,
                )

            if self.resident:
                self._tts.lm.to("cuda")
                self._tts.lm.tie_weights()
                self._tts.snac.to("cuda")
                self._tts.vocos.to("cuda")
                self._tts.device = "cuda"
                gc.collect()
                torch.cuda.empty_cache()
                self._fast_runner = _CudaGraphLlamaRunner(self._tts.lm)

            self._build_prompt = inference_module.build_prompt
            self._ids_to_codes = inference_module.ids_to_codes
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:
            raise RuntimeError(
                "Indic-Speak files were downloaded, but model initialization "
                "failed. Check the complete traceback above for a missing "
                "Python dependency or decoder-loading error."
            ) from exc

        self._torch = torch
        ready_dev = "CUDA" if self.resident else "CPU"
        print(f"Indic-Speak is ready on {ready_dev}.")

    @staticmethod
    def _find_local_snapshot(repo_id: str) -> Optional[Path]:
        repo_dir = MODEL_CACHE_DIR / "hub" / f"models--{repo_id.replace('/', '--')}"
        refs_main = repo_dir / "refs" / "main"
        if refs_main.is_file():
            snap = repo_dir / "snapshots" / refs_main.read_text(encoding="utf-8").strip()
            if (snap / "config.json").is_file():
                return snap
        snaps = repo_dir / "snapshots"
        if snaps.is_dir():
            for snap in snaps.iterdir():
                if (snap / "config.json").is_file():
                    return snap
        return None

    def _resolve_snapshot(self, snapshot_download) -> Path:
        local = self._find_local_snapshot(MODEL_ID)
        if local is not None and (local / "inference.py").is_file():
            return local
        try:
            return Path(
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

    def _move_models(self, target_device: str) -> None:
        if self.resident and target_device == "cpu":
            return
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

    @staticmethod
    def _resolve_language_and_speaker(
        language: str, speaker: Optional[str] = None
    ) -> tuple[str, str]:
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty string.")
        normalized_language = language.strip().title()
        if speaker is not None and speaker.strip():
            return normalized_language, speaker.strip()
        if normalized_language in DEFAULT_SPEAKERS:
            return normalized_language, DEFAULT_SPEAKERS[normalized_language]
        print(
            f"[WARNING] No dedicated voice mapped for {normalized_language!r} in "
            f"Indic-Speak; trying fallback voice {FALLBACK_SPEAKER!r}."
        )
        return normalized_language, FALLBACK_SPEAKER

    def synthesize(
        self,
        text: str,
        language: str,
        output_path: Optional[Union[str, Path]] = None,
        speaker: Optional[str] = None,
    ) -> Path:
        """Generate a WAV file from text in any supported Indic-Speak language."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        normalized_language, resolved_speaker = self._resolve_language_and_speaker(
            language, speaker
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

        print(
            f"Generating {normalized_language} speech "
            f"with the {resolved_speaker} voice on {self.compute_device}..."
        )
        try:
            if self.compute_device == "cuda":
                self._move_models("cuda")

            clean_text = text.strip()
            max_tokens = min(2520, max(450, len(clean_text) * 14))
            prompt = self._build_prompt(self._tts.tok, clean_text, resolved_speaker)

            synth_start = time.perf_counter()
            with self._torch.inference_mode():
                if self._fast_runner is not None and self._tts.device == "cuda":
                    new_ids = list(
                        self._fast_runner.iter_generate(
                            prompt,
                            (self._tts._eos, self._tts.tok.eos_token_id),
                            max_new_tokens=max_tokens,
                        )
                    )
                else:
                    ids = self._torch.tensor([prompt], device=self._tts.device)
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
                    del ids, gen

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
                del codes, z_q, wav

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

    def synthesize_stream(
        self,
        text: str,
        language: str,
        chunk_frames: int = 8,
        context_frames: int = 2,
        speaker: Optional[str] = None,
    ):
        """Yield 24 kHz float32 PCM chunks incrementally as SNAC frames are generated."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")
        normalized_language, resolved_speaker = self._resolve_language_and_speaker(
            language, speaker
        )
        if self._fast_runner is None or self._tts.device != "cuda":
            wav_path = self.synthesize(
                text=text, language=normalized_language, speaker=resolved_speaker
            )
            import soundfile as sf

            audio, _ = sf.read(str(wav_path), dtype="float32")
            yield audio
            return

        clean_text = text.strip()
        max_tokens = min(2520, max(450, len(clean_text) * 14))
        prompt = self._build_prompt(self._tts.tok, clean_text, resolved_speaker)
        base = self._tts._base
        hi = base + 7 * 4096

        audio_tokens: list[int] = []
        emitted_frames = 0
        # 1 SNAC frame (7 tokens) expands 4x in from_codes and 512x in Vocos = 2048 samples.
        samples_per_frame = 2048

        def _decode_slice(start_f: int, end_f: int):
            sub_toks = audio_tokens[start_f * 7 : end_f * 7]
            codes = self._ids_to_codes(sub_toks, base, self._tts.device)
            z_q = self._tts.snac.quantizer.from_codes(codes)
            return self._tts.vocos(z_q.float())[0, 0].clamp(-1, 1).float().cpu().numpy()

        with self._torch.inference_mode():
            for tok_id in self._fast_runner.iter_generate(
                prompt,
                (self._tts._eos, self._tts.tok.eos_token_id),
                max_new_tokens=max_tokens,
            ):
                if base <= tok_id < hi:
                    audio_tokens.append(tok_id)
                    total_frames = len(audio_tokens) // 7
                    # Wait for right context frames before emitting interior frames cleanly.
                    ready_until = total_frames - context_frames
                    if ready_until - emitted_frames >= chunk_frames:
                        ctx_start = max(0, emitted_frames - context_frames)
                        wav = _decode_slice(ctx_start, total_frames)
                        left_trim = (emitted_frames - ctx_start) * samples_per_frame
                        emit_count = ready_until - emitted_frames
                        right_end = left_trim + emit_count * samples_per_frame
                        emitted_frames = ready_until
                        yield wav[left_trim:right_end]
                elif tok_id in (self._tts._eos, self._tts.tok.eos_token_id):
                    break

            total_frames = len(audio_tokens) // 7
            if total_frames > emitted_frames:
                ctx_start = max(0, emitted_frames - context_frames)
                wav = _decode_slice(ctx_start, total_frames)
                left_trim = (emitted_frames - ctx_start) * samples_per_frame
                yield wav[left_trim:]


def _run_test(language: str) -> None:
    test_texts = {
        "Hindi": "नमस्ते! यह मेरे लाइव ट्रांसलेटर का परीक्षण है।",
        "Marathi": "नमस्कार! ही माझ्या लाइव्ह ट्रान्सलेटरची चाचणी आहे.",
        "Telugu": "నమస్కారం! ఇది నా లైవ్ ట్రాన్స్‌లేటర్ పరీక్ష.",
    }
    normalized = language.strip().title()
    text = test_texts.get(normalized, f"Testing {normalized} speech synthesis.")

    tts = IndicSpeakTTS()
    tts.synthesize(
        text=text,
        language=normalized,
        output_path=AUDIO_OUTPUT_DIR / f"indic_speak_test_{normalized.lower()}.wav",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test Indic-Speak text-to-speech"
    )
    parser.add_argument(
        "--language",
        default="Telugu",
        help="Target language for sample speech (default: Telugu).",
    )
    args = parser.parse_args()
    _run_test(args.language)
