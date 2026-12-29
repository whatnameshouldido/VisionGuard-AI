from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import torch
from PIL import Image

from ml.datasets.transforms import build_evaluation_transform, to_rgb
from ml.training.classifier import load_classifier


class InvalidImageError(ValueError):
    """The input is not a readable JPEG or PNG."""


class ImagePixelLimitError(InvalidImageError):
    """The image exceeds the maximum decoded size."""


def read_rgb(image_source, *, max_pixels: int | None = None):
    try:
        with Image.open(image_source) as image:
            if image.format not in ("JPEG", "PNG"):
                raise InvalidImageError("Only JPEG and PNG images are supported.")
            if max_pixels is not None and image.width * image.height > max_pixels:
                raise ImagePixelLimitError("Image exceeds the decoded size limit.")
            return to_rgb(image)
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImageError("Could not read a valid JPEG or PNG image.") from error


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]
    architecture: str
    inference_ms: float


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose auto, cpu, or cuda for the inference device.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    return torch.device(device)


def summarize_prediction(labels, probabilities, architecture, started):
    inference_ms = (perf_counter() - started) * 1000
    scores = dict(zip(labels, probabilities))
    label = max(scores, key=scores.__getitem__)
    return Prediction(label, scores[label], scores, architecture, inference_ms)


class AppleClassifier:
    backend = "pytorch"

    def __init__(self, checkpoint: Path, device: str = "auto"):
        self.device = resolve_device(device)
        with checkpoint.open("rb") as source:
            self.checkpoint_sha256 = file_digest(source, "sha256").hexdigest()
            source.seek(0)
            model, metadata = load_classifier(source)
        self.model = model.to(self.device)
        self.architecture = metadata["architecture"]
        self.labels = sorted(metadata["label_map"], key=metadata["label_map"].__getitem__)
        self.transform = build_evaluation_transform()

    @torch.inference_mode()
    def predict(self, image_source: str | Path | BinaryIO) -> Prediction:
        batch = self.transform(read_rgb(image_source)).unsqueeze(0).to(self.device)
        start = perf_counter()
        probabilities = self.model(batch).softmax(dim=1)[0].tolist()
        return summarize_prediction(self.labels, probabilities, self.architecture, start)
