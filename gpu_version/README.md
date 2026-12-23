# CUDA pipeline

This folder mirrors the model, initialization helpers, simulation, aggregation,
and calibration pipeline. The AgentTorch runner automatically puts initialized
tensors and learnable parameters on CUDA when CUDA is available. The substeps
preserve the input tensor device, and aggregation uses Torch tensor operations
on CUDA after reading each CSV. CSV parsing and writing remain CPU-side.
The GPU runner omits unused per-substep CPU trajectory snapshots.

Use a CUDA-enabled PyTorch build and a compatible AgentTorch installation.
Running the scripts requires an available CUDA device; they fail with an
explicit error instead of silently falling back to CPU.

## Windows CUDA environment

Use a PyTorch version that still exposes `torch.jit.script`; the installed
PyTorch Geometric version uses it during import. For example, the official
PyTorch previous-versions page lists this Windows CUDA 13.2 build:

```powershell
conda create -n tfg-gpu python=3.12 pip -y
conda activate tfg-gpu
python -m pip install --upgrade pip
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install agent_torch==0.6.0
```

Check the Torch and PyTorch Geometric imports before running the pipeline:

```powershell
python -c "import torch; from torch_geometric.nn import MessagePassing; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA device')"
```

Use the PyTorch installation selector or its [previous versions page](https://pytorch.org/get-started/previous-versions/)
for another supported CUDA wheel. Avoid installing an unpinned latest Torch
build into this environment unless it is confirmed compatible with
PyTorch Geometric's `torch.jit.script` import.

From the repository root in PowerShell:

```powershell
python .\gpu_version\main.py
python .\gpu_version\data_aggregation.py
python .\gpu_version\calibration.py
```

Pass `-c` to select another experiment configuration. The bundled config uses
the synthetic experiment set 3 data and writes outputs beside that dataset,
matching the original pipeline.
