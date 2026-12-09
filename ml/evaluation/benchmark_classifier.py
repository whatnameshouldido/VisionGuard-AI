import argparse
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch

from ml.datasets.dataloader import build_dataloader
from ml.training.classifier import load_classifier


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def benchmark(checkpoint_path, device, image, warmup, iterations):
    model, checkpoint = load_classifier(checkpoint_path)
    model.to(device)
    for _ in range(warmup):
        model(image)
    synchronize(device)

    times_ms = []
    for _ in range(iterations):
        started = perf_counter()
        model(image)
        synchronize(device)
        times_ms.append((perf_counter() - started) * 1000)

    return {
        "architecture": checkpoint["architecture"],
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "median_ms": statistics.median(times_ms),
        "p95_ms": statistics.quantiles(times_ms, n=100, method="inclusive")[94],
    }


def main():
    parser = argparse.ArgumentParser(description="Compare single-image model-forward latency.")
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations < 2:
        parser.error("Use nonnegative warmup and at least two measured iterations.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    device = torch.device(args.device)
    torch.set_num_threads(1)
    loader = build_dataloader("val", 1, 0, False)
    images, _ = next(iter(loader))
    image = images.to(device)
    results = {
        "device": str(device),
        "input_shape": list(image.shape),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "cpu_threads": torch.get_num_threads(),
        "models": [
            benchmark(path, device, image, args.warmup, args.iterations)
            for path in args.checkpoints
        ],
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
