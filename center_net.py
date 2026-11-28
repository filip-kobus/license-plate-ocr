"""Learned character segmentation: a small CNN that predicts character centers.

The network looks at one row of characters (height ROW_INPUT_HEIGHT) and
outputs, for every second pixel column (OUTPUT_STRIDE):

- a heatmap: how likely a character center lies in that column,
- the character's width, top, and bottom (relative to the row height).

A plate is decoded by taking the strongest local maxima of the heatmap (as
many as the row holds characters) and building a box around each.

Two-row (motorcycle) plates are cut into two overlapping row images at fixed
fractions of the plate height (TWO_ROW_SPANS). The rows of the rectified
plates are stable enough for that (see notebook 02a).

Training uses CenterNet-style losses (Zhou et al., "Objects as Points", 2019)
reduced to one dimension: a penalty-reduced focal loss on a Gaussian heatmap
and an L1 loss on the sizes at the true centers.
"""

from dataclasses import dataclass
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data_manager import PlateRegion, char_boxes_in_crop, plate_height, plate_rows, rectify_plate
from segmentation import plate_rows as image_rows


ROW_INPUT_HEIGHT = 48
TWO_ROW_SPANS = ((0.0, 0.65), (0.5, 1.0))
ROW_COUNTS = {1: (7,), 2: (3, 4)}  # characters per row: car, motorcycle
OUTPUT_STRIDE = 2  # one output column per 2 input columns
HEATMAP_SIGMA = 1.25  # in output columns


# --------------------------------------------------------------------------
# Plate -> row images


@dataclass(frozen=True)
class RowView:
    image: np.ndarray  # BGR, height ROW_INPUT_HEIGHT
    y0: int  # top of the row in the plate
    scale: float  # row image pixels per plate pixel


def row_views(plate: np.ndarray, rows: int) -> list[RowView]:
    height, width = plate.shape[:2]
    spans = ((0.0, 1.0),) if rows == 1 else TWO_ROW_SPANS
    views = []
    for start, end in spans:
        y0, y1 = round(start * height), round(end * height)
        scale = ROW_INPUT_HEIGHT / (y1 - y0)
        resized = cv2.resize(
            plate[y0:y1],
            (_even(width * scale), ROW_INPUT_HEIGHT),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        views.append(RowView(resized, y0, scale))
    return views


def _even(width: float) -> int:
    """Row image widths are multiples of OUTPUT_STRIDE (and at least 8)."""
    return max(8, OUTPUT_STRIDE * round(width / OUTPUT_STRIDE))


def split_boxes(boxes: np.ndarray, rows: int) -> list[np.ndarray]:
    """Annotated boxes of each row (characters are listed in reading order)."""
    counts = ROW_COUNTS[rows]
    return np.split(boxes, np.cumsum(counts)[:-1])


# --------------------------------------------------------------------------
# Model


def _conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def _conv1d(channels: int, dilation: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm1d(channels),
        nn.ReLU(inplace=True),
    )


class CenterNet1D(nn.Module):
    """Row image (3 x 48 x W) -> 4 x W/2: heatmap logit, width, top, bottom."""

    def __init__(self, channels: int = 32):
        super().__init__()
        c = channels
        self.features = nn.Sequential(
            _conv(3, c), _conv(c, c), nn.MaxPool2d((2, OUTPUT_STRIDE)),  # 24
            _conv(c, 2 * c), _conv(2 * c, 2 * c), nn.MaxPool2d((2, 1)),  # 12
            _conv(2 * c, 4 * c), _conv(4 * c, 4 * c), nn.MaxPool2d((2, 1)),  # 6
            # Collapse the remaining height: one feature vector per column.
            nn.Conv2d(4 * c, 4 * c, (ROW_INPUT_HEIGHT // 8, 1), bias=False),
            nn.BatchNorm2d(4 * c),
            nn.ReLU(inplace=True),
        )
        # Dilated 1D convolutions see neighbouring characters along the row.
        self.context = nn.Sequential(*(_conv1d(4 * c, d) for d in (1, 2, 4, 8)))
        self.head = nn.Conv1d(4 * c, 4, 1)
        nn.init.constant_(self.head.bias[0], -2.0)  # start with a mostly empty heatmap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).squeeze(2)
        return self.head(self.context(x))


# --------------------------------------------------------------------------
# Data


def _to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).float().div(255).sub(0.5)


def _targets(boxes: np.ndarray, image_width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heatmap, sizes (3, ...) and center mask over the output columns."""
    width = image_width // OUTPUT_STRIDE
    columns = np.arange(width, dtype=np.float32)
    heatmap = np.zeros(width, np.float32)
    sizes = np.zeros((3, width), np.float32)
    mask = np.zeros(width, np.float32)
    for x, y, w, h in boxes.astype(np.float32):
        center = (x + w / 2) / OUTPUT_STRIDE
        heatmap = np.maximum(heatmap, np.exp(-((columns - center) ** 2) / (2 * HEATMAP_SIGMA**2)))
        index = int(np.clip(np.floor(center), 0, width - 1))
        heatmap[index] = 1.0
        sizes[:, index] = (w / ROW_INPUT_HEIGHT, y / ROW_INPUT_HEIGHT, (y + h) / ROW_INPUT_HEIGHT)
        mask[index] = 1.0
    return heatmap, sizes, mask


def _photometric(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    image = image.astype(np.float32)
    if rng.random() < 0.3:
        image = image[:, :, rng.permutation(3)]
    if rng.random() < 0.2:
        image = np.repeat(image.mean(axis=2, keepdims=True), 3, axis=2)
    if rng.random() < 0.2:
        image = 255 - image  # flips the polarity: dark-on-light <-> light-on-dark
    contrast = rng.uniform(0.6, 1.4)
    brightness = rng.uniform(-40, 40)
    image = (image - 128) * contrast + 128 + brightness
    if rng.random() < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < 0.3:
        image = image + rng.normal(0, rng.uniform(2, 8), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


class RowDataset(Dataset):
    """Row images with targets; with `augment`, a new random version every time."""

    def __init__(self, regions: list[PlateRegion], augment: bool, seed: int = 0):
        self.items = [
            (index, row)
            for index, region in enumerate(regions)
            for row in range(plate_rows(region.corners))
        ]
        self.regions = regions
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, item: int):
        index, row = self.items[item]
        region = self.regions[index]
        rng = np.random.default_rng((self.seed, self.epoch, item))
        corners = region.corners
        if self.augment:
            # Jitter each corner by up to 6% of the plate height: simulates the
            # annotation noise and an imprecise plate detector.
            plate_h = float(np.ptp(corners[:, 1]))
            corners = corners + rng.uniform(-0.06, 0.06, corners.shape).astype(np.float32) * plate_h
            limit = np.asarray(region.image.shape[1::-1], np.float32) - 1
            corners = np.clip(corners, 0, limit)
        rows = plate_rows(region.corners)
        height = plate_height(region.corners)
        plate = rectify_plate(region.image, corners, height)
        boxes = char_boxes_in_crop(region.char_boxes, corners, height)

        view = row_views(plate, rows)[row]
        row_boxes = split_boxes(boxes, rows)[row].astype(np.float32)
        row_boxes[:, 1] -= view.y0
        row_boxes *= view.scale
        image = view.image
        if self.augment:
            stretch = rng.uniform(0.9, 1.1)
            new_width = _even(image.shape[1] * stretch)
            row_boxes[:, [0, 2]] *= new_width / image.shape[1]
            image = cv2.resize(image, (new_width, ROW_INPUT_HEIGHT), interpolation=cv2.INTER_LINEAR)
            image = _photometric(image, rng)
        heatmap, sizes, mask = _targets(row_boxes, image.shape[1])
        return _to_tensor(image), torch.from_numpy(heatmap), torch.from_numpy(sizes), torch.from_numpy(mask)


def collate(batch):
    """Pad row images to the widest one; `valid` marks real (unpadded) columns."""
    width = max(item[0].shape[2] for item in batch)
    out = width // OUTPUT_STRIDE
    images = torch.zeros(len(batch), 3, ROW_INPUT_HEIGHT, width)
    heatmaps = torch.zeros(len(batch), out)
    sizes = torch.zeros(len(batch), 3, out)
    masks = torch.zeros(len(batch), out)
    valid = torch.zeros(len(batch), out)
    for i, (image, heatmap, size, mask) in enumerate(batch):
        w, o = image.shape[2], heatmap.shape[0]
        images[i, :, :, :w] = image
        images[i, :, :, w:] = image[:, :, -1:]  # repeat the last column
        heatmaps[i, :o], sizes[i, :, :o], masks[i, :o], valid[i, :o] = heatmap, size, mask, 1
    return images, heatmaps, sizes, masks, valid


# --------------------------------------------------------------------------
# Loss and training


def loss_fn(output, heatmap, sizes, mask, valid, size_weight: float = 5.0):
    logits = output[:, 0]
    probability = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    positive = mask
    negative = (1 - mask) * valid
    # Penalty-reduced focal loss (CenterNet): columns near a center are
    # penalised less for predicting a high value.
    pos_loss = -(torch.log(probability) * (1 - probability) ** 2 * positive).sum()
    neg_loss = -(torch.log(1 - probability) * probability**2 * (1 - heatmap) ** 4 * negative).sum()
    centers = positive.sum().clamp(min=1)
    size_loss = (F.l1_loss(output[:, 1:], sizes, reduction="none") * positive[:, None]).sum()
    return (pos_loss + neg_loss) / centers + size_weight * size_loss / (3 * centers)


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 2e-3
    weight_decay: float = 1e-4
    channels: int = 32
    workers: int = 6
    seed: int = 0


def train(
    train_regions: list[PlateRegion],
    validation_regions: list[PlateRegion],
    config: TrainConfig = TrainConfig(),
    evaluate=None,
    log=print,
):
    """Train and keep the weights with the best `evaluate(model)` score.

    `evaluate(model) -> float` is called after every epoch (e.g. plate
    accuracy on the validation split). Returns (model, history).
    """
    torch.manual_seed(config.seed)
    model = CenterNet1D(config.channels)
    dataset = RowDataset(train_regions, augment=True, seed=config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps = config.epochs * ((len(dataset) + config.batch_size - 1) // config.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, config.learning_rate, total_steps=steps)

    history, best_score, best_state = [], -1.0, None
    for epoch in range(config.epochs):
        dataset.epoch = epoch
        loader = DataLoader(
            dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate,
            num_workers=config.workers, generator=torch.Generator().manual_seed(config.seed + epoch),
        )
        model.train()
        start, total, batches = time.perf_counter(), 0.0, 0
        for images, heatmaps, sizes, masks, valid in loader:
            loss = loss_fn(model(images), heatmaps, sizes, masks, valid)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total, batches = total + loss.item(), batches + 1
        score = evaluate(model) if evaluate else float("nan")
        history.append({"epoch": epoch + 1, "loss": total / batches, "score": score})
        log(f"epoch {epoch + 1:>2}  loss {total / batches:.3f}  validation {score:.1%}  "
            f"({time.perf_counter() - start:.0f} s)")
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, history


# --------------------------------------------------------------------------
# Inference


@torch.no_grad()
def predict_row(model: CenterNet1D, image: np.ndarray) -> np.ndarray:
    """Raw output for one row image: (4, W), heatmap already passed through sigmoid."""
    output = model(_to_tensor(image)[None])[0]
    output[0] = torch.sigmoid(output[0])
    return output.numpy()


def decode_row(output: np.ndarray, count: int, window: int = 5) -> np.ndarray:
    """Boxes (x, y, w, h) in row-image pixels for the `count` strongest peaks."""
    heat = output[0]
    padded = np.pad(heat, window // 2, constant_values=-1)
    local_max = np.lib.stride_tricks.sliding_window_view(padded, window).max(axis=1)
    peaks = np.flatnonzero(heat >= local_max)
    peaks = peaks[np.argsort(-heat[peaks], kind="stable")][:count]
    peaks = np.sort(peaks)
    boxes = []
    for index in peaks:
        width, top, bottom = output[1:, index] * ROW_INPUT_HEIGHT
        width = max(width, 2.0)
        center = (index + 0.5) * OUTPUT_STRIDE
        boxes.append((center - width / 2, top, width, max(bottom - top, 2.0)))
    return np.asarray(boxes, np.float32).reshape(-1, 4)


def segment_plate_cnn(model: CenterNet1D, plate: np.ndarray) -> np.ndarray:
    """Character boxes (x, y, w, h) on a rectified plate, in reading order."""
    height, width = plate.shape[:2]
    rows = image_rows(plate)
    boxes = []
    for view, count in zip(row_views(plate, rows), ROW_COUNTS[rows]):
        row_boxes = decode_row(predict_row(model, view.image), count) / view.scale
        row_boxes[:, 1] += view.y0
        boxes.append(row_boxes)
    boxes = np.concatenate(boxes)
    x0 = np.clip(np.round(boxes[:, 0]), 0, width - 1)
    y0 = np.clip(np.round(boxes[:, 1]), 0, height - 1)
    x1 = np.clip(np.round(boxes[:, 0] + boxes[:, 2]), x0 + 1, width)
    y1 = np.clip(np.round(boxes[:, 1] + boxes[:, 3]), y0 + 1, height)
    return np.stack([x0, y0, x1 - x0, y1 - y0], axis=1).astype(np.int32)


def save(model: CenterNet1D, path) -> None:
    torch.save({"channels": model.head.in_channels // 4, "state": model.state_dict()}, path)


def load(path) -> CenterNet1D:
    checkpoint = torch.load(path, map_location="cpu")
    model = CenterNet1D(checkpoint["channels"])
    model.load_state_dict(checkpoint["state"])
    return model.eval()
