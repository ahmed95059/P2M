"""LoRA (Low-Rank Adaptation) helpers for fine-tuning large models on limited VRAM."""

from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F


def _autocast_disabled(device_type: str):
    if device_type in ("cuda", "cpu"):
        return torch.autocast(device_type=device_type, enabled=False)
    return nullcontext()


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper for nn.Linear."""

    def __init__(self, original: nn.Linear, rank: int = 16, alpha: float = 1.0):
        super().__init__()
        self.original = original
        self.original.requires_grad_(False)

        in_f = original.in_features
        out_f = original.out_features
        device = original.weight.device
        dtype = original.weight.dtype

        self.lora_A = nn.Parameter(torch.randn(rank, in_f, device=device, dtype=dtype) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=device, dtype=dtype))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.original(x)
        with _autocast_disabled(x.device.type):
            x_lora = x.to(dtype=self.lora_A.dtype)
            lora = F.linear(F.linear(x_lora, self.lora_A), self.lora_B) * self.scale
        if lora.dtype != base.dtype:
            lora = lora.to(dtype=base.dtype)
        return base + lora


class LoRAConv2d(nn.Module):
    """Low-Rank Adaptation wrapper for nn.Conv2d (1x1 factorisation)."""

    def __init__(self, original: nn.Conv2d, rank: int = 16, alpha: float = 1.0):
        super().__init__()
        self.original = original
        self.original.requires_grad_(False)

        out_c = original.out_channels
        in_c = original.in_channels
        device = original.weight.device
        dtype = original.weight.dtype

        self.lora_A = nn.Parameter(torch.randn(rank, in_c, 1, 1, device=device, dtype=dtype) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_c, rank, 1, 1, device=device, dtype=dtype))
        self.scale = alpha / rank
        self.stride = original.stride
        self.padding = original.padding
        self.dilation = original.dilation
        self.groups = original.groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.original(x)
        with _autocast_disabled(x.device.type):
            x_lora = x.to(dtype=self.lora_A.dtype)
            mid = F.conv2d(x_lora, self.lora_A)
            lora = F.conv2d(mid, self.lora_B) * self.scale
        if lora.dtype != base.dtype:
            lora = lora.to(dtype=base.dtype)
        return base + lora


class LoRAConv1d(nn.Module):
    """Low-Rank Adaptation wrapper for nn.Conv1d (1x1 factorisation)."""

    def __init__(self, original: nn.Conv1d, rank: int = 16, alpha: float = 1.0):
        super().__init__()
        self.original = original
        self.original.requires_grad_(False)

        out_c = original.out_channels
        in_c = original.in_channels
        device = original.weight.device
        dtype = original.weight.dtype

        self.lora_A = nn.Parameter(torch.randn(rank, in_c, 1, device=device, dtype=dtype) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_c, rank, 1, device=device, dtype=dtype))
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.original(x)
        with _autocast_disabled(x.device.type):
            x_lora = x.to(dtype=self.lora_A.dtype)
            mid = F.conv1d(x_lora, self.lora_A)
            lora = F.conv1d(mid, self.lora_B) * self.scale
        if lora.dtype != base.dtype:
            lora = lora.to(dtype=base.dtype)
        return base + lora


def _inject_single_module(module: nn.Module, child_name: str, child: nn.Module, rank: int, alpha: float):
    if isinstance(child, nn.Linear):
        setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
        return child_name
    if isinstance(child, nn.Conv2d):
        setattr(module, child_name, LoRAConv2d(child, rank=rank, alpha=alpha))
        return child_name
    if isinstance(child, nn.Conv1d):
        setattr(module, child_name, LoRAConv1d(child, rank=rank, alpha=alpha))
        return child_name
    if isinstance(child, nn.Sequential) and len(child) > 0:
        first = child[0]
        if isinstance(first, nn.Linear):
            child[0] = LoRALinear(first, rank=rank, alpha=alpha)
            return f"{child_name}.0"
        if isinstance(first, nn.Conv2d):
            child[0] = LoRAConv2d(first, rank=rank, alpha=alpha)
            return f"{child_name}.0"
        if isinstance(first, nn.Conv1d):
            child[0] = LoRAConv1d(first, rank=rank, alpha=alpha)
            return f"{child_name}.0"
    return None


def inject_lora(model: nn.Module, rank: int = 16, alpha: float = 1.0, target_modules: list[str] | None = None):
    """Inject LoRA adapters into attention-related Linear and Conv2d layers.

    Returns the list of injected module names for logging.
    """
    if target_modules is None:
        target_modules = ["to_q", "to_k", "to_v", "to_out", "proj_in", "proj_out", "qkv", "to_qkv"]

    injected = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name not in target_modules:
                continue
            injected_name = _inject_single_module(module, child_name, child, rank=rank, alpha=alpha)
            if injected_name is not None:
                injected.append(f"{name}.{injected_name}" if name else injected_name)
    return injected


def lora_parameters(model: nn.Module):
    """Yield only LoRA parameters (lora_A, lora_B) from the model."""
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            yield param


def save_lora_state(model: nn.Module):
    """Extract only LoRA state dict entries."""
    return {k: v for k, v in model.state_dict().items() if "lora_A" in k or "lora_B" in k}


def load_lora_state(model: nn.Module, state_dict: dict):
    """Load LoRA weights into a model that already has LoRA injected."""
    model.load_state_dict(state_dict, strict=False)
