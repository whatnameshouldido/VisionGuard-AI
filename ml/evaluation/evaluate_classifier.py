import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ml.datasets.dataloader import build_dataloader
from ml.training.classifier import load_classifier, run_epoch


def main():
    parser = argparse.ArgumentParser(description="Evaluate an apple classifier checkpoint on the test split.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and nonnegative workers.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name if args.device == "auto" else args.device)
    try:
        model, checkpoint = load_classifier(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    model.to(device)
    loader = build_dataloader("test", args.batch_size, args.num_workers, device.type == "cuda")
    test = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    metrics = {
        "checkpoint": str(args.checkpoint),
        "architecture": checkpoint["architecture"],
        "epoch": checkpoint["epoch"],
        "device": str(device),
        "num_samples": len(loader.dataset),
        "test": test,
    }
    report_path = args.checkpoint.with_suffix(".test.json")
    report_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Test accuracy {test['accuracy']:.4f} | test macro F1 {test['macro_f1']:.4f}")
    print(f"Test results: {report_path}")


if __name__ == "__main__":
    main()
