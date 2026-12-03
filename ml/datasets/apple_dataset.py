import csv
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset


class AppleDataset(Dataset):
    def __init__(self, manifest: Path, project_root: Path, transform):
        self.transform = transform
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            self.samples = [
                (project_root / row["file_path"], int(row["label"]))
                for row in csv.DictReader(file)
            ]
        if not self.samples:
            raise ValueError(f"No images listed in {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        return self.transform(rgb), label
