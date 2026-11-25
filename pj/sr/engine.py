"""Full-image inference. No tiling: global-fusion weights depend on the full image."""
from __future__ import annotations

import statistics
import time

import torch
from torch.nn import functional as F

from .metrics import rgb_metrics


def bicubic(lr):
    return F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False, antialias=False)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate_pairs(model, pairs, device, protocol, warmup=0, repeats=0, save_callback=None):
    if warmup < 0 or repeats < 0:
        raise ValueError("warmup and repeats must be nonnegative")
    if model is not None:
        model.eval()
    rows = []
    predict = model if model is not None else bicubic
    for index in range(len(pairs)):
        lr, hr, sample_id = pairs[index]
        batch = lr.unsqueeze(0).to(device)
        durations = []
        if repeats:
            for _ in range(warmup):
                predict(batch)
            synchronize(device)
            for _ in range(repeats):
                synchronize(device)
                start = time.perf_counter()
                prediction = predict(batch)
                synchronize(device)
                durations.append((time.perf_counter() - start) * 1000)
        else:
            prediction = predict(batch)
        result = prediction[0].float().cpu()
        row = {
            "id": sample_id, "camera": pairs.samples[index]["camera"],
            "lr_width": lr.shape[-1], "lr_height": lr.shape[-2],
            **rgb_metrics(result, hr, protocol),
        }
        if durations:
            row["forward_ms"] = statistics.mean(durations)
        rows.append(row)
        if save_callback:
            save_callback(sample_id, result.clamp(0, 1))
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset")
    summary = {
        "image_count": len(rows),
        "psnr_rgb_db": statistics.mean(row["psnr_rgb_db"] for row in rows),
        "ssim_rgb": statistics.mean(row["ssim_rgb"] for row in rows),
    }
    if repeats:
        summary["mean_forward_ms"] = statistics.mean(row["forward_ms"] for row in rows)
    return rows, summary

