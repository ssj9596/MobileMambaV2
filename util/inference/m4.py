'CPU and MPS inference.'
import copy
import os
from pathlib import Path
import runpy

import torch


def load_model(config, checkpoint, *, device="cpu", ema=True, fuse=True):
    'Load a model for CPU or MPS inference.'
    device = torch.device(device)
    if device.type not in {"cpu", "mps"}:
        raise ValueError("Apple deployment supports device='cpu' or 'mps'")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available; use an Apple silicon Mac and an MPS-enabled PyTorch")
    # Use PyTorch wavelet operators on CPU and MPS.
    os.environ["MOBILEMAMBA_WAVELET_IMPL"] = "orig"
    config_path = Path(config)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    cfg = copy.deepcopy(runpy.run_path(str(config_path))["model"])
    cfg.model_kwargs.update(checkpoint_path=str(checkpoint), ema=ema, strict=True, fuse=False)
    from model import get_model
    from model.mobilemamba.mobilemamba import replace_batchnorm
    net = get_model(cfg).eval()
    if fuse:
        replace_batchnorm(net)
    return net.to(device=device, dtype=torch.float32)


def synchronize(device):
    if torch.device(device).type == "mps":
        torch.mps.synchronize()
