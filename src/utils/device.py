"""Hardware detection and device selection."""

from __future__ import annotations

import multiprocessing
import platform

import torch


def get_device() -> torch.device:
    """Select CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def should_use_amp(device: torch.device) -> bool:
    """Enable AMP on any CUDA GPU (critical for < 6 GB VRAM cards at 256x256)."""
    return device.type == "cuda"


def get_hardware_info() -> dict:
    """Gather OS, Python, PyTorch, CUDA, GPU, and CPU information."""
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cpu_cores": multiprocessing.cpu_count(),
    }

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_bytes = getattr(props, "total_memory", getattr(props, "total_mem", 0))
        info["gpu_vram_gb"] = round(vram_bytes / (1024 ** 3), 1)
        info["cuda_version"] = torch.version.cuda
    else:
        info["gpu_name"] = "None (CUDA not available in current PyTorch build)"
        info["gpu_vram_gb"] = 0

    return info
