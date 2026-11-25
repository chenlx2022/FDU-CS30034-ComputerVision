"""Explicit RGB float-image evaluation; no Y conversion or 8-bit quantization."""
from __future__ import annotations

import math

import numpy as np
import torch
from skimage.metrics import structural_similarity

from .utils import validate_protocol


def rgb_metrics(prediction: torch.Tensor, reference: torch.Tensor, protocol: dict) -> dict:
    validate_protocol(protocol)
    if prediction.shape != reference.shape or prediction.ndim != 3 or prediction.shape[0] != 3:
        raise ValueError("Metrics require matching 3 x H x W RGB tensors")
    if not torch.isfinite(prediction).all() or not torch.isfinite(reference).all():
        raise ValueError("Non-finite image values")
    if reference.min().item() < 0 or reference.max().item() > 1:
        raise ValueError("Reference must be in [0, 1]")
    prediction = prediction.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy().astype(np.float64)
    reference = reference.detach().float().cpu().permute(1, 2, 0).numpy().astype(np.float64)
    border = protocol["border"]
    if border:
        prediction = prediction[border:-border, border:-border]
        reference = reference[border:-border, border:-border]
    if min(reference.shape[:2]) < protocol["ssim_win_size"]:
        raise ValueError("Image too small for 11x11 SSIM after border cropping")
    mse = float(np.mean((prediction - reference) ** 2))
    psnr = math.inf if mse == 0 else -10.0 * math.log10(mse)
    ssim = structural_similarity(
        reference, prediction, data_range=1.0, channel_axis=-1,
        win_size=11, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, K1=0.01, K2=0.03,
    )
    return {"psnr_rgb_db": psnr, "ssim_rgb": float(ssim)}


def metric_description(protocol: dict) -> dict:
    validate_protocol(protocol)
    return {
        **protocol, "color": "RGB", "prediction_clipping": [0.0, 1.0],
        "quantize_before_metrics": False,
        "psnr": "10*log10(1/MSE), with MSE averaged over H,W,RGB",
        "ssim": "Gaussian, K1=0.01,K2=0.03,population covariance, mean of RGB channel SSIM",
        "aggregation": "unweighted arithmetic mean of per-image scores",
        "bicubic": "torch.interpolate(scale_factor=2,mode=bicubic,align_corners=False,antialias=False)",
    }

