import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from config import (
    DATA_SOURCE_DIR,
    EXCLUDED_VEHICLE_TYPES,
    ONE_ROW_PLATE_HEIGHT,
    TWO_ROW_PLATE_HEIGHT,
    TWO_ROW_MAX_ASPECT,
)


TRACK_SPLITS = (
    (range(1, 61), "training"),
    (range(61, 91), "validation"),
    (range(91, 151), "testing"),
)


def parse_annotation(annotation_path: Path) -> tuple[str, np.ndarray]:
    fields: dict[str, str] = {}
    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip()] = value.strip()

    plate = fields.get("plate", "")
    if not plate:
        raise ValueError(f"Missing plate label in {annotation_path}")

    try:
        points = [
            tuple(float(coordinate) for coordinate in point.split(","))
            for point in fields["corners"].split()
        ]
    except (KeyError, ValueError) as error:
        raise ValueError(f"Invalid corners in {annotation_path}") from error

    corners = np.asarray(points, dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError(
            f"Expected four x,y corner points in {annotation_path}, "
            f"got {corners.shape}"
        )
    if not cv2.isContourConvex(corners):
        raise ValueError(f"Plate corners are not a convex quadrilateral: {annotation_path}")

    return plate, corners


def parse_vehicle_type(annotation_path: Path) -> str:
    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() == "type":
            return value.strip()
    raise ValueError(f"Missing vehicle type in {annotation_path}")


def parse_char_boxes(annotation_path: Path, plate: str) -> np.ndarray:
    """Return per-character boxes (x, y, w, h) in source-image pixels."""
    boxes: dict[int, tuple[float, ...]] = {}
    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        key = key.strip()
        if separator and key.startswith("char "):
            try:
                index = int(key.removeprefix("char "))
                box = tuple(float(number) for number in value.split())
            except ValueError as error:
                raise ValueError(f"Invalid {key!r} in {annotation_path}") from error
            if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
                raise ValueError(f"Invalid {key!r} box in {annotation_path}")
            boxes[index] = box

    if sorted(boxes) != list(range(1, len(plate) + 1)):
        raise ValueError(
            f"Expected character boxes 1..{len(plate)} for plate {plate!r} "
            f"in {annotation_path}, got {sorted(boxes)}"
        )
    return np.asarray([boxes[i] for i in sorted(boxes)], dtype=np.float32)


def get_track_directory(track_id: int, source_dir: Path = DATA_SOURCE_DIR) -> Path:
    for track_range, split_name in TRACK_SPLITS:
        if track_id in track_range:
            track_directory = source_dir / split_name / f"track{track_id:04d}"
            if not track_directory.is_dir():
                raise FileNotFoundError(f"Track directory not found: {track_directory}")
            return track_directory

    raise ValueError(f"Track ID must be between 1 and 150, got {track_id}")


def get_license_plate(track_id: int, source_dir: Path = DATA_SOURCE_DIR) -> str:
    track_directory = get_track_directory(track_id, source_dir)
    annotation_files = sorted(track_directory.glob("*.txt"))
    if not annotation_files:
        raise FileNotFoundError(f"No annotation files found in {track_directory}")

    plate, _ = parse_annotation(annotation_files[0])
    return plate


def plate_size(corners: np.ndarray) -> tuple[float, float]:
    """Plate (width, height) in source pixels, averaging opposite sides."""
    corners = np.asarray(corners, dtype=np.float32)
    width = (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3])) / 2
    height = (np.linalg.norm(corners[3] - corners[0]) + np.linalg.norm(corners[2] - corners[1])) / 2
    return float(width), float(height)


def plate_rows(corners: np.ndarray) -> int:
    """1 for car plates, 2 for two-row (motorcycle) plates, by aspect ratio."""
    width, height = plate_size(corners)
    return 2 if width / height < TWO_ROW_MAX_ASPECT else 1


def plate_height(corners: np.ndarray) -> int:
    """Target height of the rectified plate, depending on its layout."""
    return TWO_ROW_PLATE_HEIGHT if plate_rows(corners) == 2 else ONE_ROW_PLATE_HEIGHT


def rectify_plate(
    image: np.ndarray,
    corners: np.ndarray,
    output_height: int | None = None,
) -> np.ndarray:
    """Warp the plate to a rectangle; height defaults to `plate_height(corners)`."""
    if output_height is None:
        output_height = plate_height(corners)
    if output_height < 1:
        raise ValueError(f"Output height must be positive, got {output_height}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a color image with three channels")

    corners = np.asarray(corners, dtype=np.float32)
    if corners.shape != (4, 2) or not cv2.isContourConvex(corners):
        raise ValueError("Expected four corners forming a convex quadrilateral")

    image_height, image_width = image.shape[:2]
    if (
        np.any(corners[:, 0] < 0)
        or np.any(corners[:, 0] >= image_width)
        or np.any(corners[:, 1] < 0)
        or np.any(corners[:, 1] >= image_height)
    ):
        raise ValueError("Plate corners fall outside the source image")

    transform, output_width = _plate_transform(corners, output_height)
    return cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
    )


def _plate_transform(
    corners: np.ndarray, output_height: int
) -> tuple[np.ndarray, int]:
    corners = np.asarray(corners, dtype=np.float32)
    top_width = np.linalg.norm(corners[1] - corners[0])
    bottom_width = np.linalg.norm(corners[2] - corners[3])
    left_height = np.linalg.norm(corners[3] - corners[0])
    right_height = np.linalg.norm(corners[2] - corners[1])
    source_width = (top_width + bottom_width) / 2
    source_height = (left_height + right_height) / 2
    if source_width <= 0 or source_height <= 0:
        raise ValueError("Plate corners describe a zero-area rectangle")

    output_width = max(1, round(output_height * source_width / source_height))
    destination = np.asarray(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(corners, destination), output_width


def char_boxes_in_crop(
    char_boxes: np.ndarray,
    corners: np.ndarray,
    output_height: int | None = None,
) -> np.ndarray:
    """Map source-image character boxes to integer (x, y, w, h) in the crop.

    Each box's four corners are warped with the plate's perspective transform
    and the result is the clipped axis-aligned bounding box in the crop.
    """
    if output_height is None:
        output_height = plate_height(corners)
    transform, output_width = _plate_transform(corners, output_height)
    char_boxes = np.asarray(char_boxes, dtype=np.float32)
    x, y, w, h = (char_boxes[:, i] for i in range(4))
    box_corners = np.stack(
        [
            np.stack([x, y], axis=1),
            np.stack([x + w, y], axis=1),
            np.stack([x + w, y + h], axis=1),
            np.stack([x, y + h], axis=1),
        ],
        axis=1,
    )
    warped = cv2.perspectiveTransform(
        box_corners.reshape(-1, 1, 2), transform
    ).reshape(-1, 4, 2)

    x0 = np.clip(np.floor(warped[:, :, 0].min(axis=1)), 0, output_width)
    y0 = np.clip(np.floor(warped[:, :, 1].min(axis=1)), 0, output_height)
    x1 = np.clip(np.ceil(warped[:, :, 0].max(axis=1)), 0, output_width)
    y1 = np.clip(np.ceil(warped[:, :, 1].max(axis=1)), 0, output_height)
    return np.stack([x0, y0, x1 - x0, y1 - y0], axis=1).astype(np.int32)


@dataclass(frozen=True)
class PlateSample:
    """One annotated frame. Coordinates are in source-image pixels."""

    image_path: Path
    split: str
    track_id: str
    vehicle_type: str
    plate: str
    corners: np.ndarray
    char_boxes: np.ndarray


def load_samples(
    split: str,
    source_dir: Path = DATA_SOURCE_DIR,
    excluded_vehicle_types: tuple[str, ...] = EXCLUDED_VEHICLE_TYPES,
) -> list[PlateSample]:
    """Read the annotations of one split (no images are decoded)."""
    split_directory = Path(source_dir) / split
    if not split_directory.is_dir():
        raise FileNotFoundError(f"Dataset split not found: {split_directory}")

    samples = []
    for annotation_path in sorted(split_directory.glob("*/*.txt")):
        vehicle_type = parse_vehicle_type(annotation_path)
        if vehicle_type in excluded_vehicle_types:
            continue
        image_path = annotation_path.with_suffix(".png")
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found for {annotation_path}")
        plate, corners = parse_annotation(annotation_path)
        samples.append(
            PlateSample(
                image_path=image_path,
                split=split,
                track_id=annotation_path.parent.name,
                vehicle_type=vehicle_type,
                plate=plate,
                corners=corners,
                char_boxes=parse_char_boxes(annotation_path, plate),
            )
        )
    if not samples:
        raise ValueError(f"No samples found in {split_directory}")
    return samples


@dataclass(frozen=True)
class PlateRegion:
    """Source pixels around one plate, cut out once and kept in memory.

    Decoding a full 1920x1080 PNG takes ~80 ms, while rectifying a plate takes
    under 1 ms. Keeping only this small region lets the plate be rectified on
    the fly (with any height or corner jitter) without decoding again.
    Coordinates are relative to the region's top-left corner.
    """

    sample: PlateSample
    image: np.ndarray
    corners: np.ndarray
    char_boxes: np.ndarray


def load_plate_region(sample: PlateSample, margin: float = 0.5) -> PlateRegion:
    """Decode the frame and keep the plate plus `margin` x plate height around it."""
    image = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {sample.image_path}")

    corners = sample.corners
    pad = margin * float(np.ptp(corners[:, 1]))
    x0 = max(0, int(np.floor(corners[:, 0].min() - pad)))
    y0 = max(0, int(np.floor(corners[:, 1].min() - pad)))
    x1 = min(image.shape[1], int(np.ceil(corners[:, 0].max() + pad)) + 1)
    y1 = min(image.shape[0], int(np.ceil(corners[:, 1].max() + pad)) + 1)

    offset = np.asarray([x0, y0], dtype=np.float32)
    char_boxes = sample.char_boxes.copy()
    char_boxes[:, :2] -= offset
    return PlateRegion(
        sample=sample,
        image=image[y0:y1, x0:x1].copy(),
        corners=corners - offset,
        char_boxes=char_boxes,
    )


def load_plate_regions(
    samples: list[PlateSample], margin: float = 0.5, workers: int = 8
) -> list[PlateRegion]:
    """Load many regions in parallel (OpenCV releases the GIL while decoding)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda s: load_plate_region(s, margin), samples))


def rectify_region(
    region: PlateRegion, output_height: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rectified plate and its character boxes (x, y, w, h) in it.

    The height defaults to `plate_height` for the plate's layout.
    """
    if output_height is None:
        output_height = plate_height(region.corners)
    crop = rectify_plate(region.image, region.corners, output_height)
    boxes = char_boxes_in_crop(region.char_boxes, region.corners, output_height)
    return crop, boxes


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the plate label of a track.")
    parser.add_argument("track_id", type=int, help="Track number, 1-150.")
    parser.add_argument("--source-dir", type=Path, default=DATA_SOURCE_DIR)
    args = parser.parse_args()
    print(get_license_plate(args.track_id, args.source_dir))


if __name__ == "__main__":
    main()
