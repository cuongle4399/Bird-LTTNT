"""Utility functions: reproducibility, checkpointing, class mapping, and latency benchmarking."""

import json
import os
import random
import time
from typing import Any, Dict, Optional

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Lock random seeds across Python, NumPy, and PyTorch for reproducible splits and episodes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_class_name(raw_name: str) -> str:
    """Convert '001.Black_footed_Albatross' -> 'Black footed Albatross'."""
    name = raw_name.strip()
    if "." in name and name.split(".", 1)[0].isdigit():
        name = name.split(".", 1)[1]
    return name.replace("_", " ")


def save_json(data: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def get_file_size_mb(path: str) -> float:
    if not os.path.exists(path):
        return 0.0
    return os.path.getsize(path) / (1024.0 * 1024.0)


@torch.no_grad()
def benchmark_inference_ms(
    fn,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup: int = 10,
    runs: int = 50,
) -> float:
    """Measure average single-image inference time in milliseconds with proper CUDA synchronization."""
    x = sample_input.to(device)
    for _ in range(warmup):
        _ = fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(runs):
        _ = fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / runs
    return round(elapsed_ms, 3)


def get_peak_vram_gb(device: Optional[torch.device] = None) -> float:
    if device is None:
        device = get_device()
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 3)
