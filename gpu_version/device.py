import torch


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "gpu_version requires a CUDA-enabled PyTorch installation and "
            "an available CUDA device"
        )
    return torch.device("cuda", torch.cuda.current_device())
