import torch
from torch.utils.data import DataLoader

from .apple_dataset import AppleDataset
from .dataset_splitter import OUTPUT_DIR, PROJECT_ROOT
from .transforms import build_transforms


def build_dataloader(split, batch_size, num_workers, pin_memory, *, seed=None):
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown dataset split: {split}")
    training, evaluation = build_transforms()
    is_training = split == "train"
    transform = training if is_training else evaluation
    generator = torch.Generator().manual_seed(seed) if is_training and seed is not None else None
    dataset = AppleDataset(OUTPUT_DIR / f"{split}.csv", PROJECT_ROOT, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_training,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
