"""Shared PyTorch native weight-only INT4 and dynamic-activation INT8 helpers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int4Linear(nn.Module):
    """Weight-only INT4 linear layer backed by PyTorch tinygemm int4pack_mm."""

    def __init__(self, weight_bf16: torch.Tensor, group_size: int = 128) -> None:
        super().__init__()
        n, k = weight_bf16.shape
        if k % group_size != 0:
            raise ValueError(
                f"in_features ({k}) must be divisible by group_size ({group_size})."
            )

        self.in_features = k
        self.out_features = n
        self.group_size = group_size

        w = weight_bf16.to("cuda", dtype=torch.float32).view(
            n, k // group_size, group_size
        )
        w_min = w.amin(dim=-1)
        w_max = w.amax(dim=-1)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
        q = (
            torch.round((w - w_min.unsqueeze(-1)) / scale.unsqueeze(-1))
            .clamp(0, 15)
            .to(torch.int32)
            .view(n, k)
        )
        zp = w_min + 8.0 * scale
        packed = ((q[:, 0::2] << 4) | q[:, 1::2]).to(torch.uint8)
        weight_int4 = torch._convert_weight_to_int4pack(packed, 2)
        scale_and_zeros = (
            torch.stack([scale.t(), zp.t()], dim=-1).to(torch.bfloat16).contiguous()
        )
        self.register_buffer("weight_int4", weight_int4)
        self.register_buffer("scale_and_zeros", scale_and_zeros)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        out = torch._weight_int4pack_mm(
            x.reshape(-1, self.in_features),
            self.weight_int4,
            self.group_size,
            self.scale_and_zeros,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


class Int8Linear(nn.Module):
    """Per-channel symmetric weight-only INT8 linear layer."""

    def __init__(self, weight_bf16: torch.Tensor) -> None:
        super().__init__()
        n, k = weight_bf16.shape
        self.in_features = k
        self.out_features = n

        w = weight_bf16.to("cuda", dtype=torch.float32)
        scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        w_int8 = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        self.register_buffer("weight_int8", w_int8)
        self.register_buffer("scale", scale.to(torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_int8.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w)


def quantize_linear_layers(
    root_module: nn.Module,
    group_size: int = 128,
    target_device: str = "cuda",
    mode: str = "int4",
) -> None:
    """Replace compatible nn.Linear children inside root_module with Int4Linear or Int8Linear."""
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"int4", "int8"}:
        raise ValueError(f"Unsupported quantization mode: {mode!r}. Use 'int4' or 'int8'.")

    for _, mod in list(root_module.named_modules()):
        for attr, child in list(mod.named_children()):
            if (
                isinstance(child, nn.Linear)
                and child.bias is None
                and child.in_features % 8 == 0
                and child.out_features % 8 == 0
                and (normalized_mode == "int8" or child.in_features % group_size == 0)
            ):
                q_layer = (
                    Int8Linear(child.weight.data)
                    if normalized_mode == "int8"
                    else Int4Linear(child.weight.data, group_size=group_size)
                )
                if target_device != "cuda":
                    q_layer = q_layer.to(target_device)
                setattr(mod, attr, q_layer)
