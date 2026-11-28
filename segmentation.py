"""Classical character segmentation of a rectified license plate.

Pipeline (see docs/konspekt.md, steps 2-3):

1. grayscale + contrast equalisation (CLAHE),
2. Otsu binarisation, tried in both polarities (dark-on-light and
   light-on-dark plates),
3. morphological opening to remove specks,
4. connected components filtered by size and aspect ratio, then by
   alignment with the other characters,
5. vertical projection to split components that hold several characters,
6. boxes sorted left to right.

Two-row (motorcycle) plates, recognised by their aspect ratio, are first cut
into rows at the minimum of the horizontal projection. Each row then goes
through steps 4-6 on its own (3 letters on top, 4 digits below), and the
boxes are returned in reading order: top row, then bottom row.

All sizes are relative to the height of one row of characters, so the
parameters do not depend on the chosen crop height.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from config import TWO_ROW_MAX_ASPECT


PLATE_LENGTH = 7
TWO_ROW_COUNTS = (3, 4)  # letters on top, digits below


@dataclass(frozen=True)
class SegmentationParams:
    clahe_clip_limit: float = 2.0
    clahe_grid: int = 4
    open_kernel: int = 2
    # Fraction of the row height cleared along each plate edge, so the plate
    # frame does not connect with characters into one component.
    border: float = 0.1
    # Two-row plates: the cut between rows is searched in this band of the
    # plate height.
    row_cut_band: tuple[float, float] = (0.35, 0.65)
    # Accepted component size, relative to plate height.
    min_height: float = 0.3
    max_height: float = 0.8
    max_aspect: float = 1.3  # width / height of a single component
    # Foreground pixels / box area. Characters fill ~30-70% of their box;
    # almost fully filled boxes are background gaps (wrong polarity).
    min_fill: float = 0.15
    max_fill: float = 0.9
    narrow_aspect: float = 0.4
    # Alignment with the median character.
    max_center_offset: float = 0.25  # |dy| / median height
    min_relative_height: float = 0.6
    max_relative_height: float = 1.4
    # Expected width / height of one character, used to split merged blobs.
    char_aspect: float = 0.65
    split_threshold: float = 1.5  # split when width > threshold * expected
    expected_count: int = PLATE_LENGTH
    # Polarities tried; the one giving the more plausible result is kept.
    polarities: tuple[str, ...] = ("dark-on-light", "light-on-dark")


# Tuned on the training split. In two-row plates the characters fill most of
# their row and touch the dark top area of the plate, and CLAHE amplifies that
# area, so these plates use their own parameters.
ONE_ROW_PARAMS = SegmentationParams()
TWO_ROW_PARAMS = SegmentationParams(
    clahe_clip_limit=0.01,  # effectively no CLAHE
    border=0.15,
    max_height=0.95,
    min_relative_height=0.5,
    max_relative_height=1.6,
)


def default_params(rows: int) -> SegmentationParams:
    return TWO_ROW_PARAMS if rows == 2 else ONE_ROW_PARAMS


@dataclass(frozen=True)
class SegmentationResult:
    boxes: np.ndarray  # (n, 4) int: x, y, w, h, sorted left to right
    binary: np.ndarray  # characters white on black, chosen polarity
    polarity: str  # "dark-on-light" or "light-on-dark"
    rows: int  # 1 or 2
    row_cut: int | None  # y of the cut between rows (two-row plates)


def preprocess(plate: np.ndarray, params: SegmentationParams) -> np.ndarray:
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    clahe = cv2.createCLAHE(
        clipLimit=params.clahe_clip_limit,
        tileGridSize=(params.clahe_grid, params.clahe_grid),
    )
    return clahe.apply(gray)


def plate_rows(plate: np.ndarray) -> int:
    """1 or 2 rows of characters, from the rectified plate's aspect ratio."""
    height, width = plate.shape[:2]
    return 2 if width / height < TWO_ROW_MAX_ASPECT else 1


def binarize(
    gray: np.ndarray, invert: bool, params: SegmentationParams, rows: int = 1
) -> np.ndarray:
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
    if params.open_kernel > 1:
        kernel = np.ones((params.open_kernel, params.open_kernel), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    height, width = binary.shape
    band = max(1, round(params.border * height / rows))
    binary[:band] = 0
    binary[-band:] = 0
    binary[:, :band] = 0
    binary[:, -band:] = 0
    return binary


def _components(binary: np.ndarray, params: SegmentationParams) -> np.ndarray:
    plate_height = binary.shape[0]
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for x, y, w, h, area in stats[1:count]:
        if not params.min_height * plate_height <= h <= params.max_height * plate_height:
            continue
        if w > params.max_aspect * h * PLATE_LENGTH:
            continue  # spans the plate: frame or a merged row
        if area < params.min_fill * w * h:
            continue
        # Narrow strokes (1, I) fill their box almost entirely, so the upper
        # bound applies only to boxes wide enough to be a background gap.
        if w > params.narrow_aspect * h and area > params.max_fill * w * h:
            continue
        boxes.append((x, y, w, h))
    return np.asarray(boxes, dtype=np.int32).reshape(-1, 4)


def _keep_aligned(boxes: np.ndarray, params: SegmentationParams) -> np.ndarray:
    if len(boxes) == 0:
        return boxes
    # Single characters set the reference size; merged blobs are wide, not tall.
    single = boxes[boxes[:, 2] <= params.max_aspect * boxes[:, 3]]
    reference = single if len(single) else boxes
    median_height = np.median(reference[:, 3])
    median_center = np.median(reference[:, 1] + reference[:, 3] / 2)

    centers = boxes[:, 1] + boxes[:, 3] / 2
    relative = boxes[:, 3] / median_height
    keep = (
        (np.abs(centers - median_center) <= params.max_center_offset * median_height)
        & (relative >= params.min_relative_height)
        & (relative <= params.max_relative_height)
    )
    return boxes[keep]


def _split_wide(
    boxes: np.ndarray, binary: np.ndarray, params: SegmentationParams
) -> np.ndarray:
    result = []
    for x, y, w, h in boxes:
        expected = params.char_aspect * h
        parts = round(w / expected)
        if w <= params.split_threshold * expected or parts < 2:
            result.append((x, y, w, h))
            continue
        # Cut at the projection minimum near each evenly spaced split point.
        profile = binary[y : y + h, x : x + w].sum(axis=0).astype(np.float64)
        cuts = [0]
        window = max(1, round(w / parts / 4))
        for i in range(1, parts):
            guess = round(i * w / parts)
            lo, hi = max(1, guess - window), min(w - 1, guess + window + 1)
            cuts.append(lo + int(np.argmin(profile[lo:hi])))
        cuts.append(w)
        for left, right in zip(cuts, cuts[1:]):
            if right - left < 2:
                continue
            # Tighten the vertical extent to the pixels of this part.
            rows = np.flatnonzero(binary[y : y + h, x + left : x + right].any(axis=1))
            if len(rows) == 0:
                continue
            result.append((x + left, y + rows[0], right - left, rows[-1] - rows[0] + 1))
    return np.asarray(result, dtype=np.int32).reshape(-1, 4)


def _limit_count(boxes: np.ndarray, expected: int) -> np.ndarray:
    """Drop the boxes whose height deviates most from the median."""
    if len(boxes) <= expected:
        return boxes
    deviation = np.abs(boxes[:, 3] - np.median(boxes[:, 3]))
    keep = np.sort(np.argsort(deviation, kind="stable")[:expected])
    return boxes[keep]


def _segment_row(
    binary: np.ndarray, params: SegmentationParams, expected: int
) -> np.ndarray:
    """Segment one row of characters; sizes are relative to `binary`'s height."""
    boxes = _components(binary, params)
    boxes = _keep_aligned(boxes, params)
    boxes = _split_wide(boxes, binary, params)
    boxes = _keep_aligned(boxes, params)
    boxes = boxes[np.argsort(boxes[:, 0], kind="stable")] if len(boxes) else boxes
    return _limit_count(boxes, expected)


def find_row_cut(binary: np.ndarray, params: SegmentationParams) -> int:
    """Row with the fewest foreground pixels in the middle band of the plate."""
    height = binary.shape[0]
    lo = round(params.row_cut_band[0] * height)
    hi = max(lo + 1, round(params.row_cut_band[1] * height))
    profile = (binary[lo:hi] > 0).sum(axis=1)
    # Take the middle of the widest run of minimal rows.
    minimal = np.flatnonzero(profile == profile.min())
    runs = np.split(minimal, np.flatnonzero(np.diff(minimal) > 1) + 1)
    widest = max(runs, key=len)
    return lo + int(widest[len(widest) // 2])


def _segment_binary(
    binary: np.ndarray, params: SegmentationParams, rows: int
) -> tuple[np.ndarray, int | None]:
    if rows == 1:
        return _segment_row(binary, params, params.expected_count), None

    cut = find_row_cut(binary, params)
    parts = []
    for (top, bottom), expected in zip(((0, cut), (cut, binary.shape[0])), TWO_ROW_COUNTS):
        boxes = _segment_row(binary[top:bottom], params, expected)
        boxes[:, 1] += top
        parts.append(boxes)
    return np.concatenate(parts), cut


def _score(boxes: np.ndarray, expected: int) -> tuple[float, float]:
    """Lower is better: distance from the expected count, then height spread."""
    if len(boxes) == 0:
        return (float(expected), 0.0)
    spread = float(np.std(boxes[:, 3]) / max(1.0, np.mean(boxes[:, 3])))
    return (abs(len(boxes) - expected), spread)


def segment_plate(
    plate: np.ndarray, params: SegmentationParams | None = None
) -> SegmentationResult:
    """Find character boxes on a rectified plate image (BGR or grayscale).

    Without `params`, the defaults for the plate's layout (one or two rows)
    are used.
    """
    rows = plate_rows(plate)
    if params is None:
        params = default_params(rows)
    gray = preprocess(plate, params)
    candidates = []
    for polarity in params.polarities:
        binary = binarize(gray, polarity == "dark-on-light", params, rows)
        boxes, cut = _segment_binary(binary, params, rows)
        candidates.append((_score(boxes, params.expected_count), polarity, boxes, binary, cut))
    _, polarity, boxes, binary, cut = min(candidates, key=lambda c: c[0])
    return SegmentationResult(
        boxes=boxes, binary=binary, polarity=polarity, rows=rows, row_cut=cut
    )
