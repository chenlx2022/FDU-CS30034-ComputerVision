"""Plot recorded training loss and validation scores; never invent missing data."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No logged observations: {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    training = read_rows(args.run_dir / "train.csv")
    validation = read_rows(args.run_dir / "validation.csv")
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot([int(r["step"]) for r in training], [float(r["l1"]) for r in training])
    axes[0].set(title="Training reconstruction loss", xlabel="Optimizer step", ylabel="Mean L1 (RGB range 0-1)")
    for axis, metric, title, unit in ((axes[1], "psnr_rgb_db", "Validation RGB PSNR", "PSNR (dB)"),
                                      (axes[2], "ssim_rgb", "Validation RGB SSIM", "SSIM (unitless)")):
        axis.plot([int(r["step"]) for r in validation], [float(r[metric]) for r in validation])
        axis.set(title=title, xlabel="Optimizer step", ylabel=unit)
    figure.suptitle(f"Recorded logs: {args.run_dir.name}; L1 averaged over each logging interval")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()

