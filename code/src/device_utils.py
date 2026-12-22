from __future__ import annotations

import os
from contextlib import nullcontext

import torch


def get_device(config, context: str = "run") -> torch.device:
    requested = str(config.get("device", "cuda")).lower()
    require_cuda = bool(config.get("require_cuda", requested.startswith("cuda")))

    if requested.startswith("cuda"):
        visible_devices = config.get("cuda_visible_devices")
        if visible_devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(visible_devices)

        if not torch.cuda.is_available():
            message = (
                "CUDA is not available, but this project is configured to use the "
                "NVIDIA GPU only. Reinstall the CUDA-enabled PyTorch wheel with "
                "`uv sync` and check the NVIDIA driver with `nvidia-smi`."
            )
            if require_cuda:
                raise RuntimeError(message)
            print(f"{message} Falling back to CPU for {context}.")
            return torch.device("cpu")

        device_index = int(config.get("cuda_device_index", 0))
        device_count = torch.cuda.device_count()
        if device_index < 0 or device_index >= device_count:
            raise ValueError(
                f"cuda_device_index={device_index} is invalid; "
                f"PyTorch can see {device_count} CUDA device(s)."
            )

        torch.cuda.set_device(device_index)
        torch.backends.cuda.matmul.allow_tf32 = bool(config.get("allow_tf32", True))
        torch.backends.cudnn.allow_tf32 = bool(config.get("allow_tf32", True))

        props = torch.cuda.get_device_properties(device_index)
        total_gb = props.total_memory / 1024**3
        print(f"Using CUDA device {device_index} for {context}: {props.name} ({total_gb:.1f} GB)")
        return torch.device(f"cuda:{device_index}")

    if requested == "cpu":
        if require_cuda:
            raise RuntimeError("CPU was requested while require_cuda=True.")
        print(f"Using CPU for {context}.")
        return torch.device("cpu")

    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        if require_cuda:
            raise RuntimeError("MPS was requested while require_cuda=True.")
        print(f"Using MPS for {context}.")
        return torch.device("mps")

    raise RuntimeError(f"Unsupported or unavailable device setting: {requested}")


def amp_enabled(config, device: torch.device) -> bool:
    return bool(config.get("use_amp", False)) and device.type == "cuda"


def make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)
