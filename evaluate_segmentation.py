"""Evaluate character segmentation against the annotated character boxes.

The annotated boxes are loose and often shifted by a few pixels, while the
segmentation returns tight boxes. Narrow characters (`1`, `I`) then get a low
IoU even when they are found correctly. Two match criteria are reported:

- **center**: the predicted box's center lies inside the annotated box
  (main criterion),
- **IoU >= `--iou`**: the stricter, common detection criterion.

Matching is one-to-one. For each criterion the report gives:

- character precision / recall / F1,
- plate accuracy: exactly 7 boxes, each matching the annotated character at
  the same position (this is what the classifier needs),
- distribution of the number of boxes found,
- segmentation time per plate.

Tune on `training` / `validation`; run on `testing` only for the final report.
"""

import argparse
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import DATA_SOURCE_DIR
from data_manager import PlateRegion, load_plate_regions, load_samples, rectify_region
from segmentation import PLATE_LENGTH, SegmentationParams, segment_plate


def iou_matrix(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    if len(predicted) == 0 or len(truth) == 0:
        return np.zeros((len(predicted), len(truth)))
    p = predicted[:, None, :].astype(np.float64)
    t = truth[None, :, :].astype(np.float64)
    x0 = np.maximum(p[..., 0], t[..., 0])
    y0 = np.maximum(p[..., 1], t[..., 1])
    x1 = np.minimum(p[..., 0] + p[..., 2], t[..., 0] + t[..., 2])
    y1 = np.minimum(p[..., 1] + p[..., 3], t[..., 1] + t[..., 3])
    intersection = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = p[..., 2] * p[..., 3] + t[..., 2] * t[..., 3] - intersection
    return intersection / np.maximum(union, 1e-9)


def center_matrix(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """True where the predicted box's center lies inside the annotated box."""
    if len(predicted) == 0 or len(truth) == 0:
        return np.zeros((len(predicted), len(truth)), dtype=bool)
    cx = predicted[:, 0] + predicted[:, 2] / 2
    cy = predicted[:, 1] + predicted[:, 3] / 2
    t = truth.astype(np.float64)
    return (
        (cx[:, None] >= t[None, :, 0])
        & (cx[:, None] <= t[None, :, 0] + t[None, :, 2])
        & (cy[:, None] >= t[None, :, 1])
        & (cy[:, None] <= t[None, :, 1] + t[None, :, 3])
    )


def match_boxes(predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> list[float]:
    """IoUs of one-to-one matches among `valid` pairs (greedy, highest IoU first)."""
    ious = iou_matrix(predicted, truth)
    matched = []
    used_p, used_t = set(), set()
    for flat in np.argsort(-ious, axis=None):
        i, j = np.unravel_index(flat, ious.shape)
        if not valid[i, j] or i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        matched.append(float(ious[i, j]))
    return matched


def plate_correct(predicted: np.ndarray, valid: np.ndarray) -> bool:
    """Exactly one predicted box per character, in the right order."""
    return valid.shape[0] == valid.shape[1] == PLATE_LENGTH and bool(np.all(np.diag(valid)))


@dataclass(frozen=True)
class PlateEvaluation:
    region: PlateRegion
    predicted: np.ndarray
    truth: np.ndarray
    center_ious: list[float]  # IoUs of the center-criterion matches
    iou_matches: int
    plate_correct: bool  # center criterion
    plate_correct_iou: bool
    polarity: str
    seconds: float


def evaluate_region(
    region: PlateRegion,
    params: SegmentationParams | None = None,
    threshold: float = 0.5,
    segmenter=None,
) -> PlateEvaluation:
    """Segment one plate and compare with the annotation.

    `segmenter(plate) -> boxes` replaces the classical method when given.
    """
    plate, truth = rectify_region(region)
    start = time.perf_counter()
    if segmenter is None:
        result = segment_plate(plate, params)
        predicted, polarity = result.boxes, result.polarity
    else:
        predicted, polarity = segmenter(plate), "n/a"
    seconds = time.perf_counter() - start

    centers = center_matrix(predicted, truth)
    iou_valid = iou_matrix(predicted, truth) >= threshold
    return PlateEvaluation(
        region=region,
        predicted=predicted,
        truth=truth,
        center_ious=match_boxes(predicted, truth, centers),
        iou_matches=len(match_boxes(predicted, truth, iou_valid)),
        plate_correct=plate_correct(predicted, centers),
        plate_correct_iou=plate_correct(predicted, iou_valid),
        polarity=polarity,
        seconds=seconds,
    )


def _prf(hits: int, predicted: int, truth: int) -> tuple[float, float, float]:
    precision = hits / predicted if predicted else 0.0
    recall = hits / truth if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    return precision, recall, f1


def summarize(evaluations: list[PlateEvaluation]) -> dict[str, float]:
    predicted = sum(len(e.predicted) for e in evaluations)
    truth = sum(len(e.truth) for e in evaluations)
    center_hits = sum(len(e.center_ious) for e in evaluations)
    iou_hits = sum(e.iou_matches for e in evaluations)
    precision, recall, f1 = _prf(center_hits, predicted, truth)
    iou_precision, iou_recall, iou_f1 = _prf(iou_hits, predicted, truth)
    ious = [i for e in evaluations for i in e.center_ious]
    return {
        "plates": len(evaluations),
        "plate_accuracy": float(np.mean([e.plate_correct for e in evaluations])),
        "char_precision": precision,
        "char_recall": recall,
        "char_f1": f1,
        "plate_accuracy_iou": float(np.mean([e.plate_correct_iou for e in evaluations])),
        "char_precision_iou": iou_precision,
        "char_recall_iou": iou_recall,
        "char_f1_iou": iou_f1,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "seven_boxes": float(np.mean([len(e.predicted) == PLATE_LENGTH for e in evaluations])),
        "ms_per_plate": 1000 * float(np.mean([e.seconds for e in evaluations])),
    }


def print_report(evaluations: list[PlateEvaluation], split: str, threshold: float = 0.5) -> None:
    """Report for all plates, then separately for each vehicle type."""
    _print_group(evaluations, f"Segmentation on {split}, all plates", threshold)
    types = Counter(e.region.sample.vehicle_type for e in evaluations)
    if len(types) > 1:
        for vehicle_type in sorted(types):
            print()
            group = [e for e in evaluations if e.region.sample.vehicle_type == vehicle_type]
            _print_group(group, f"Segmentation on {split}, {vehicle_type}", threshold)


def _print_group(evaluations: list[PlateEvaluation], title: str, threshold: float) -> None:
    m = summarize(evaluations)
    print(f"{title}: {m['plates']} plates")
    print(f"  {'':<38}{'center':>9}{f'IoU>={threshold}':>11}")
    print(f"  {'plate accuracy (7 boxes, all in place)':<38}{m['plate_accuracy']:>9.1%}{m['plate_accuracy_iou']:>11.1%}")
    print(f"  {'character precision':<38}{m['char_precision']:>9.1%}{m['char_precision_iou']:>11.1%}")
    print(f"  {'character recall':<38}{m['char_recall']:>9.1%}{m['char_recall_iou']:>11.1%}")
    print(f"  {'character F1':<38}{m['char_f1']:>9.1%}{m['char_f1_iou']:>11.1%}")
    print(f"  exactly 7 boxes:                        {m['seven_boxes']:.1%}")
    print(f"  mean IoU of matched boxes:              {m['mean_iou']:.3f}")
    print(f"  time per plate:                         {m['ms_per_plate']:.2f} ms")
    counts = Counter(len(e.predicted) for e in evaluations)
    print("  boxes found:", ", ".join(f"{n}: {counts[n]}" for n in sorted(counts)))
    by_polarity = Counter(e.polarity for e in evaluations)
    correct_by_polarity = Counter(e.polarity for e in evaluations if e.plate_correct)
    for polarity, total in by_polarity.most_common():
        print(f"  {polarity:<14} {total:>4} plates, accuracy {correct_by_polarity[polarity] / total:.1%}")


def draw(evaluation: PlateEvaluation) -> np.ndarray:
    """Plate with annotated boxes in green and predicted boxes in red."""
    plate, _ = rectify_region(evaluation.region)
    canvas = cv2.resize(plate, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    for boxes, color in ((evaluation.truth, (0, 200, 0)), (evaluation.predicted, (0, 0, 255))):
        for x, y, w, h in boxes:
            cv2.rectangle(canvas, (3 * x, 3 * y), (3 * (x + w) - 1, 3 * (y + h) - 1), color, 1)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="validation", choices=("training", "validation", "testing"))
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--source-dir", type=Path, default=DATA_SOURCE_DIR)
    parser.add_argument(
        "--save-failures",
        type=Path,
        help="Directory to write images of incorrectly segmented plates.",
    )
    args = parser.parse_args()

    regions = load_plate_regions(load_samples(args.split, args.source_dir))
    evaluations = [evaluate_region(r, None, args.iou) for r in regions]
    print_report(evaluations, args.split, args.iou)

    if args.save_failures:
        args.save_failures.mkdir(parents=True, exist_ok=True)
        failures = [e for e in evaluations if not e.plate_correct]
        for evaluation in failures:
            name = evaluation.region.sample.image_path.stem + ".png"
            cv2.imwrite(str(args.save_failures / name), draw(evaluation))
        print(f"Saved {len(failures)} failure images to {args.save_failures}")


if __name__ == "__main__":
    main()
