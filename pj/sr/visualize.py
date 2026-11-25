"""Export matched whole-image and detail comparisons from real checkpoints."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
from torch.nn import functional as F

from .data import PairedImages
from .engine import bicubic
from .model import load_model
from .utils import get_device, seed_everything, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--sample", required=True, help="Exact id from the manifest")
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--ours-checkpoint", type=Path, required=True)
    parser.add_argument("--crop", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    seed_everything(0)
    device = get_device(args.device)
    pairs = PairedImages(args.manifest, args.split, args.data_root)
    matches = [i for i, row in enumerate(pairs.samples) if row["id"] == args.sample]
    if len(matches) != 1:
        raise ValueError("sample must exactly match one id in the requested split")
    base, base_state = load_model(args.base_checkpoint, device)
    ours, ours_state = load_model(args.ours_checkpoint, device)
    if base_state["variant"] != "base" or ours_state["variant"] != "spatial":
        raise ValueError("This figure expects base and spatial checkpoints")
    if any(state["manifest_sha256"] != pairs.manifest_sha256 for state in (base_state, ours_state)):
        raise ValueError("Checkpoints and manifest must use the same split")
    if base_state["config"] != ours_state["config"]:
        raise ValueError("Use checkpoints with identical settings and seed for this comparison")
    lr, hr, sample_id = pairs[matches[0]]
    with torch.inference_mode():
        batch = lr.unsqueeze(0).to(device)
        images = [F.interpolate(batch, scale_factor=2, mode="nearest")[0].cpu(),
                  bicubic(batch)[0].cpu(), base(batch)[0].cpu(), ours(batch)[0].cpu(), hr]
    if any(not torch.isfinite(img).all() for img in images):
        raise FloatingPointError("Non-finite image")
    height, width = hr.shape[-2:]
    crop_width, crop_height = min(128, width), min(128, height)
    crop = args.crop or [(width - crop_width) // 2, (height - crop_height) // 2, crop_width, crop_height]
    x, y, cw, ch = crop
    if min(x, y) < 0 or min(cw, ch) < 1 or x + cw > width or y + ch > height:
        raise ValueError("Crop must be inside the HR image; coordinates are HR pixels")
    titles = ["LR (nearest x2)", "Bicubic", "EDSR base", "Spatial fusion", "HR reference"]
    figure, axes = plt.subplots(2, 5, figsize=(16, 7))
    for column, (title, tensor) in enumerate(zip(titles, images)):
        array = tensor.clamp(0, 1).permute(1, 2, 0).numpy()
        axes[0, column].imshow(array)
        axes[0, column].add_patch(Rectangle((x, y), cw, ch, fill=False, edgecolor="red", linewidth=1))
        axes[0, column].set_title(title)
        axes[1, column].imshow(array[y:y + ch, x:x + cw], interpolation="nearest")
        for axis in axes[:, column]:
            axis.axis("off")
    figure.suptitle(f"{sample_id} | same HR crop ({x}, {y}, {cw}, {ch})")
    figure.tight_layout()
    args.output.mkdir(parents=True)
    figure.savefig(args.output / "comparison.png", dpi=160)
    plt.close(figure)
    write_json(args.output / "figure.json", {
        "sample": sample_id, "split": args.split, "crop_hr_xywh": crop,
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "ours_checkpoint": str(args.ours_checkpoint.resolve()),
        "manifest_sha256": pairs.manifest_sha256,
        "note": "LR is enlarged with nearest-neighbor only for display; metrics use float model outputs.",
    })


if __name__ == "__main__":
    main()

