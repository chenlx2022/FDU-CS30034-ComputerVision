"""Reconstruct one RGB image without an HR reference."""
import argparse
from pathlib import Path

import torch

from .data import read_rgb
from .engine import bicubic
from .evaluate import save_image
from .model import load_model
from .utils import get_device, seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--checkpoint", type=Path)
    choice.add_argument("--bicubic", action="store_true")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.suffix.lower() != ".png":
        raise ValueError("Use a PNG output to avoid lossy recompression")
    seed_everything(0)
    device = get_device(args.device)
    lr = read_rgb(args.input).unsqueeze(0).to(device)
    predict = bicubic if args.bicubic else load_model(args.checkpoint, device)[0]
    with torch.inference_mode():
        sr = predict(lr)[0]
    if not torch.isfinite(sr).all():
        raise FloatingPointError("Non-finite reconstruction")
    save_image(args.output, sr)
    print(args.output)


if __name__ == "__main__":
    main()

