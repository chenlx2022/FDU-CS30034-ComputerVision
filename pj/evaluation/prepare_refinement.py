"""Build step zero of a paired fine-tuning run for the existing sr.train runner."""
import argparse
import copy
import csv
import json
import math
import tempfile
from pathlib import Path

import torch

from sr.model import EDSR, parameter_count
from sr.train import append_csv
from sr.utils import atomic_save, file_hash, source_hash, write_json


VARIANTS = ("base", "global", "spatial")


def initialized_model(parent, variant):
    model = EDSR(parent["config"]["model"], variant)
    missing, unexpected = model.load_state_dict(parent["model"], strict=False)
    new_weights = {name for name in model.state_dict() if name.startswith("fusions.")}
    if set(missing) != new_weights or unexpected:
        raise ValueError("Parent must supply exactly the EDSR backbone weights")
    for fusion in model.fusions.values():
        torch.nn.init.zeros_(fusion.project.weight)
        torch.nn.init.zeros_(fusion.project.bias)
    return model


def validation_start(base_run, parent):
    with (base_run / "validation.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if int(row["step"]) == parent["step"]]
    if len(rows) != 1 or float(rows[0]["psnr_rgb_db"]) != parent["validation_psnr"]:
        raise ValueError("Parent checkpoint and validation log disagree")
    if not all(math.isfinite(float(rows[0][metric])) for metric in ("psnr_rgb_db", "ssim_rgb")):
        raise ValueError("Parent validation scores must be finite")
    return {**rows[0], "step": 0}


def prepare(base_run, manifest, run, variant, seed):
    parent_path = base_run / "checkpoints" / "best.pt"
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    if parent.get("format_version") != 1 or parent["variant"] != "base":
        raise ValueError("Expected a validation-selected base checkpoint")
    if parent["source_sha256"] != source_hash() or parent["manifest_sha256"] != file_hash(manifest):
        raise ValueError("Use the parent's original source and split manifest")
    if variant not in VARIANTS or not 0 <= seed < 2**32 or seed == parent["config"]["training"]["seed"]:
        raise ValueError("Choose a supported variant and a fresh patch seed in [0, 2**32)")

    cfg = copy.deepcopy(parent["config"])
    training = cfg["training"]
    training.update(seed=seed, max_steps=2000, learning_rate=2e-5, min_learning_rate=1e-6,
                    validate_every=500)
    # The stock evaluator carries training policy into summaries, including this lineage.
    training["refinement"] = {
        "parent_checkpoint_sha256": file_hash(parent_path),
        "parent_step": parent["step"],
        "parent_seed": parent["config"]["training"]["seed"],
        "setup_sha256": file_hash(__file__),
        "initialization": "copy_backbone_zero_new_projections",
    }
    if run.exists():
        saved = json.loads((run / "refinement.json").read_text(encoding="utf-8"))
        if saved != cfg or not (run / "checkpoints/last.pt").is_file():
            raise ValueError(f"Existing run does not match this refinement: {run}")
        return

    initial_scores = validation_start(base_run, parent)
    torch.manual_seed(seed)
    model = initialized_model(parent, variant)
    weights = model.state_dict()
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"], betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=training["max_steps"], eta_min=training["min_learning_rate"])
    # Step zero is eligible for best.pt if fine-tuning never beats the parent on validation.
    state = {
        "format_version": 1, "config": cfg, "variant": variant, "parameters": parameter_count(model),
        "source_sha256": parent["source_sha256"], "manifest_sha256": parent["manifest_sha256"],
        "model": weights, "step": 0, "best_model": weights, "best_step": 0,
        "best_psnr": parent["validation_psnr"], "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "log_sum": 0.0, "log_count": 0,
        "torch_rng": torch.get_rng_state(), "cuda_rng": [],
    }
    # Publish the config, validation row and checkpoint together, on the target drive.
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run.parent, prefix=f".{variant}-") as directory:
        staged = Path(directory) / "run"
        write_json(staged / "refinement.json", cfg)
        append_csv(staged / "validation.csv", initial_scores)
        atomic_save(state, staged / "checkpoints/last.pt")
        staged.rename(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    prepare(args.base_run, args.manifest, args.run_dir, args.variant, args.seed)


if __name__ == "__main__":
    main()
