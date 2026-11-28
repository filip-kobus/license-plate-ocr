"""Train the character-center network (center_net.py) from a region cache.

The cache holds only the pixels around each plate (~100 MB instead of the 11 GB
dataset), so training can run on a remote machine:

    uv run python train_center_net.py --export-cache cache/regions.pkl    # locally
    uv run python train_center_net.py --cache cache/regions.pkl           # anywhere

The best epoch (by plate accuracy on `validation`) is saved to `--out`, and
the per-epoch history to `--out` with a `.json` suffix.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import torch

import center_net
from data_manager import load_plate_regions, load_samples
from evaluate_segmentation import evaluate_region, summarize


CACHE_SPLITS = ("training", "validation")


def export_cache(path: Path) -> None:
    regions = {split: load_plate_regions(load_samples(split)) for split in CACHE_SPLITS}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(regions, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved {sum(map(len, regions.values()))} regions to {path} "
          f"({path.stat().st_size / 1e6:.0f} MB)")


def validation_accuracy(regions):
    def evaluate(model):
        model.eval()
        segmenter = lambda plate: center_net.segment_plate_cnn(model, plate)
        return summarize([evaluate_region(r, segmenter=segmenter) for r in regions])["plate_accuracy"]

    return evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export-cache", type=Path, help="Write the region cache and exit.")
    parser.add_argument("--cache", type=Path, default=Path("cache/regions.pkl"))
    parser.add_argument("--out", type=Path, default=Path("models/center_net.pt"))
    parser.add_argument("--epochs", type=int, default=center_net.TrainConfig.epochs)
    parser.add_argument("--workers", type=int, default=center_net.TrainConfig.workers)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.export_cache:
        export_cache(args.export_cache)
        return

    with args.cache.open("rb") as file:
        regions = pickle.load(file)
    torch.set_num_threads(max(1, (os.cpu_count() or 1) - args.workers))
    config = center_net.TrainConfig(epochs=args.epochs, workers=args.workers, seed=args.seed)
    print(f"Training on {len(regions['training'])} plates, {torch.get_num_threads()} threads, {config}",
          flush=True)
    model, history = center_net.train(
        regions["training"],
        regions["validation"],
        config,
        evaluate=validation_accuracy(regions["validation"]),
        log=lambda line: print(line, flush=True),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    center_net.save(model, args.out)
    args.out.with_suffix(".json").write_text(json.dumps({"config": vars(config), "history": history}, indent=1))
    best = max(history, key=lambda h: h["score"])
    print(f"Best epoch {best['epoch']}: validation plate accuracy {best['score']:.1%}. Saved to {args.out}")


if __name__ == "__main__":
    main()
