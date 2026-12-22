import torch

from config import CUDA_DEVICE_INDEX, MIN_CUDA_MEMORY_GB


def _cuda_device_summary(index: int) -> tuple[str, float]:
    props = torch.cuda.get_device_properties(index)
    total_gb = props.total_memory / (1024 ** 3)
    return props.name, total_gb


def select_compute_device(require_cuda: bool, caller: str) -> torch.device:
    """Select a CUDA dGPU when available, optionally failing instead of falling back."""
    if not torch.cuda.is_available():
        message = (
            f">>> [{caller}] 未检测到 CUDA 独显。请确认已安装 NVIDIA 驱动、"
            "CUDA 版 PyTorch，并在终端中可用 nvidia-smi。"
        )
        if require_cuda:
            raise RuntimeError(message)
        print(f"{message} 当前改用 CPU。")
        return torch.device("cpu")

    device_count = torch.cuda.device_count()
    if device_count <= 0:
        if require_cuda:
            raise RuntimeError(f">>> [{caller}] torch.cuda 可用但没有枚举到 CUDA 设备。")
        print(f">>> [{caller}] 未枚举到 CUDA 设备，当前改用 CPU。")
        return torch.device("cpu")

    if CUDA_DEVICE_INDEX is not None:
        selected_index = int(CUDA_DEVICE_INDEX)
        if selected_index < 0 or selected_index >= device_count:
            raise ValueError(
                f"CUDA_DEVICE_INDEX={selected_index} 无效，当前可用 CUDA 设备数为 {device_count}"
            )
    else:
        selected_index = max(
            range(device_count),
            key=lambda idx: torch.cuda.get_device_properties(idx).total_memory,
        )

    name, total_gb = _cuda_device_summary(selected_index)
    if total_gb < MIN_CUDA_MEMORY_GB:
        message = (
            f">>> [{caller}] 选中的 CUDA 设备 cuda:{selected_index} ({name}) "
            f"显存仅 {total_gb:.1f} GB，低于 MIN_CUDA_MEMORY_GB={MIN_CUDA_MEMORY_GB:.1f}。"
        )
        if require_cuda:
            raise RuntimeError(message)
        print(f"{message} 当前改用 CPU。")
        return torch.device("cpu")

    torch.cuda.set_device(selected_index)
    print(
        f">>> [{caller}] 使用 CUDA 独显: cuda:{selected_index} - {name} "
        f"({total_gb:.1f} GB)"
    )
    return torch.device(f"cuda:{selected_index}")


def xgb_device_from_torch_device(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    index = device.index if device.index is not None else torch.cuda.current_device()
    return f"cuda:{index}"
