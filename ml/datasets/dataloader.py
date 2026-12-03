import torch
from torch.utils.data import DataLoader

from .apple_dataset import AppleDataset
from .dataset_splitter import OUTPUT_DIR, PROJECT_ROOT
from .transforms import build_transforms


def build_dataloaders(batch_size, num_workers, seed, pin_memory):
    training, evaluation = build_transforms()
    generator = torch.Generator().manual_seed(seed)
    return {
        split: DataLoader(
            AppleDataset(OUTPUT_DIR / f"{split}.csv", PROJECT_ROOT, transform),
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator if split == "train" else None,
        )
        for split, transform in (
            ("train", training),
            ("val", evaluation),
            ("test", evaluation),
        )
    }
