import argparse
import csv
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from config import (
    DATA_DIR,
    DATA_SOURCE_DIR,
    DEFAULT_PLATE_HEIGHT,
    EXCLUDED_VEHICLE_TYPES,
    SPLIT_NAMES,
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


def rectify_plate(
    image: np.ndarray,
    corners: np.ndarray,
    output_height: int = DEFAULT_PLATE_HEIGHT,
) -> np.ndarray:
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
    output_height: int = DEFAULT_PLATE_HEIGHT,
) -> np.ndarray:
    """Map source-image character boxes to integer (x, y, w, h) in the crop.

    Each box's four corners are warped with the plate's perspective transform
    and the result is the clipped axis-aligned bounding box in the crop.
    """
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


def _iter_images(source_dir: Path) -> Iterator[tuple[str, Path, Path]]:
    for split_name in SPLIT_NAMES:
        split_directory = source_dir / split_name
        if not split_directory.is_dir():
            raise FileNotFoundError(f"Dataset split not found: {split_directory}")

        track_directories = sorted(
            path for path in split_directory.iterdir() if path.is_dir()
        )
        if not track_directories:
            raise ValueError(f"No track directories found in {split_directory}")

        for track_directory in track_directories:
            images = sorted(track_directory.glob("*.png"))
            if not images:
                raise ValueError(f"No PNG images found in {track_directory}")
            for image_path in images:
                yield split_name, track_directory, image_path


def prepare_dataset(
    source_dir: Path = DATA_SOURCE_DIR,
    output_dir: Path = DATA_DIR,
    output_height: int = DEFAULT_PLATE_HEIGHT,
    excluded_vehicle_types: tuple[str, ...] = EXCLUDED_VEHICLE_TYPES,
) -> int:
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source dataset not found: {source_dir}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Move it aside before preparing the dataset again."
        )
    if output_height < 1:
        raise ValueError(f"Output height must be positive, got {output_height}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(
        prefix=f".{output_dir.name}-",
        dir=output_dir.parent,
    ) as temporary_directory:
        staged_output = Path(temporary_directory) / output_dir.name
        staged_output.mkdir()
        labels_path = staged_output / "labels.csv"
        characters_path = staged_output / "characters.csv"

        with (
            labels_path.open("w", encoding="utf-8", newline="") as labels_file,
            characters_path.open("w", encoding="utf-8", newline="") as chars_file,
        ):
            writer = csv.DictWriter(
                labels_file,
                fieldnames=("split", "track_id", "image", "plate"),
            )
            writer.writeheader()
            char_writer = csv.DictWriter(
                chars_file,
                fieldnames=(
                    "split", "track_id", "plate_image", "image",
                    "position", "char", "x", "y", "width", "height",
                ),
            )
            char_writer.writeheader()

            for split_name, track_directory, image_path in _iter_images(source_dir):
                annotation_path = image_path.with_suffix(".txt")
                if not annotation_path.is_file():
                    raise FileNotFoundError(
                        f"Annotation not found for image {image_path}"
                    )

                if parse_vehicle_type(annotation_path) in excluded_vehicle_types:
                    continue
                plate, corners = parse_annotation(annotation_path)
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"Could not read image: {image_path}")
                crop = rectify_plate(image, corners, output_height)
                char_boxes = char_boxes_in_crop(
                    parse_char_boxes(annotation_path, plate),
                    corners,
                    output_height,
                )

                relative_image_path = (
                    Path(split_name)
                    / track_directory.name
                    / f"{image_path.stem}.png"
                )
                destination_path = staged_output / relative_image_path
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination_path), crop):
                    raise OSError(f"Could not write image: {destination_path}")

                writer.writerow(
                    {
                        "split": split_name,
                        "track_id": track_directory.name,
                        "image": relative_image_path.as_posix(),
                        "plate": plate,
                    }
                )

                for position, (char, box) in enumerate(
                    zip(plate, char_boxes, strict=True), start=1
                ):
                    x, y, width, height = (int(value) for value in box)
                    if width == 0 or height == 0:
                        raise ValueError(
                            f"Character {position} of {image_path} falls "
                            "outside the plate crop"
                        )
                    char_relative_path = (
                        Path("characters")
                        / split_name
                        / track_directory.name
                        / f"{image_path.stem}_{position}.png"
                    )
                    char_destination = staged_output / char_relative_path
                    char_destination.parent.mkdir(parents=True, exist_ok=True)
                    char_crop = crop[y : y + height, x : x + width]
                    if not cv2.imwrite(str(char_destination), char_crop):
                        raise OSError(f"Could not write image: {char_destination}")
                    char_writer.writerow(
                        {
                            "split": split_name,
                            "track_id": track_directory.name,
                            "plate_image": relative_image_path.as_posix(),
                            "image": char_relative_path.as_posix(),
                            "position": position,
                            "char": char,
                            "x": x,
                            "y": y,
                            "width": width,
                            "height": height,
                        }
                    )
                count += 1

        if count == 0:
            raise ValueError(f"No images found in source dataset: {source_dir}")
        staged_output.rename(output_dir)

    return count


def _positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rectify and resize license-plate crops from the dataset."
    )
    parser.add_argument(
        "track_id",
        nargs="?",
        type=int,
        help="Print the plate label for a track instead of preparing the dataset.",
    )
    parser.add_argument(
        "--height",
        type=_positive_integer,
        default=DEFAULT_PLATE_HEIGHT,
        help=f"Crop height in pixels (default: {DEFAULT_PLATE_HEIGHT}).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DATA_SOURCE_DIR,
        help="Directory containing the original dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Destination for rectified crops and labels.csv.",
    )
    parser.add_argument(
        "--include-motorcycles",
        action="store_true",
        help="Keep motorcycle plates (skipped by default).",
    )
    args = parser.parse_args()

    if args.track_id is not None:
        print(get_license_plate(args.track_id, args.source_dir))
        return

    excluded = () if args.include_motorcycles else EXCLUDED_VEHICLE_TYPES
    count = prepare_dataset(
        args.source_dir, args.output_dir, args.height, excluded
    )
    print(
        f"Prepared {count} plate crops at height {args.height}px "
        f"in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
