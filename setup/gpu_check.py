"""Check local university GPU, PyTorch CUDA, and ONNX Runtime CUDA providers."""
from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys


def main() -> None:
    """Print driver, PyTorch, and ONNX Runtime GPU capability information."""
    info = {
        'python': sys.version.split()[0],
        'os': platform.platform(),
        'nvidia_smi_available': bool(shutil.which('nvidia-smi')),
    }
    if info['nvidia_smi_available']:
        try:
            result = subprocess.run(
                [
                    'nvidia-smi',
                    '--query-gpu=name,memory.total,driver_version',
                    '--format=csv,noheader',
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            info['nvidia_smi'] = (
                result.stdout.strip() if result.returncode == 0 else result.stderr.strip()
            )
        except Exception as exc:
            info['nvidia_smi_error'] = str(exc)
    if importlib.util.find_spec('torch'):
        import torch

        info['torch_version'] = torch.__version__
        info['torch_cuda_available'] = torch.cuda.is_available()
        info['torch_built_for_cuda'] = torch.version.cuda
        if torch.cuda.is_available():
            info['torch_devices'] = [
                {
                    'name': torch.cuda.get_device_name(index),
                    'vram_bytes': torch.cuda.get_device_properties(index).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ]
    else:
        info['torch_installed'] = False
    if importlib.util.find_spec('onnxruntime'):
        import onnxruntime as ort

        info['ort_version'] = ort.__version__
        info['ort_providers'] = ort.get_available_providers()
    else:
        info['onnxruntime_installed'] = False
    print(json.dumps(info, indent=2))
    if not info.get('torch_cuda_available'):
        print('\nWARNING: PyTorch cannot currently use NVIDIA CUDA. Check matching GPU wheels / drivers.')
    onnx_gpu_providers = {'CUDAExecutionProvider', 'DmlExecutionProvider'}
    if not onnx_gpu_providers.intersection(info.get('ort_providers', [])):
        print('WARNING: ONNX GPU providers unavailable. Install a compatible CUDA or DirectML ONNX Runtime build.')
    print('Provider listing is not a full kernel execution test. Run inference with the selected provider to confirm.')


if __name__ == '__main__':
    main()
