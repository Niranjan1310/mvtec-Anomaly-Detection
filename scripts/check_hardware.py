"""Phase 0: Hardware check and training plan report."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.device import get_device, get_hardware_info, should_use_amp


def main() -> None:
    """Print hardware specification and corresponding MVTec training plan."""
    print("PHASE 0: HARDWARE CHECK & TRAINING PLAN")
    print("-" * 50)

    info = get_hardware_info()
    for k, v in info.items():
        print(f"  {k:18s}: {v}")

    device = get_device()
    amp_enabled = should_use_amp(device)
    print(f"  {'selected_device':18s}: {device}")
    print(f"  {'use_amp':18s}: {amp_enabled}")
    print("-" * 50)

    if info["cuda_available"] and info["gpu_vram_gb"] >= 6:
        print("Plan: FULL GPU RUN (all 15 categories, 256x256, batch_size=32, AMP)")
    elif info["cuda_available"]:
        print(
            "Plan: LIMITED GPU RUN (< 6 GB VRAM) — "
            "5 categories (bottle, hazelnut, screw, carpet, transistor), "
            "256x256, batch_size=8, AMP"
        )
    else:
        print(
            "Plan: CPU-ONLY FALLBACK — "
            "3 categories (bottle, hazelnut, carpet), 128x128 (or install CUDA PyTorch)"
        )
    print("DataLoader num_workers: 0 (Windows)")


if __name__ == "__main__":
    main()
