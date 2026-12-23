import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

from ml.datasets.dataloader import build_dataloader
from ml.datasets.dataset_splitter import LABEL_MAP, OUTPUT_DIR, PROJECT_ROOT, RANDOM_STATE

from .classifier import ARCHITECTURES, DEFAULT_ARCHITECTURE, build_model, run_epoch
from .tracking import log_training_outputs, sha256, training_run


def main():
    parser = argparse.ArgumentParser(description="Train the apple appearance classifier.")
    parser.add_argument(
        "--architecture", choices=ARCHITECTURES, default=DEFAULT_ARCHITECTURE,
        help="Classifier architecture (default: %(default)s).",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet initialization for offline checks.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mlflow", action="store_true", help="MLflow에 학습 이력을 기록합니다.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or not 0 < args.learning_rate < float("inf"):
        parser.error("Use positive epochs, batch size and learning rate, and nonnegative workers.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_name = f"{args.architecture}_{timestamp}"
    output_dir = args.output_dir or PROJECT_ROOT / "artifacts" / "training" / run_name
    with training_run(args.mlflow, "visionguard-classifier", output_dir.name) as tracking:
        train_classifier(args, output_dir, tracking)


def train_classifier(args, output_dir: Path, tracking):
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name if args.device == "auto" else args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    loaders = {
        split: build_dataloader(
            split, args.batch_size, args.num_workers, device.type == "cuda", seed=args.seed
        )
        for split in ("train", "val")
    }

    weights = None if args.no_pretrained else ARCHITECTURES[args.architecture][1]
    model = build_model(args.architecture, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = output_dir / "best.pt"
    history = []
    best_f1 = -1.0
    best_epoch = None

    if tracking:
        params = {
            "architecture": args.architecture,
            "initial_weights": weights.name if weights else "none",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": type(optimizer).__name__,
            "num_workers": args.num_workers,
            "device": str(device),
            "seed": args.seed,
            "torch_version": str(torch.__version__),
        }
        for split, loader in loaders.items():
            params[f"{split}_samples"] = len(loader.dataset)
            params[f"{split}_manifest_sha256"] = sha256(OUTPUT_DIR / f"{split}.csv")
        tracking.log_params(params)

    print(f"Training on {device}. Outputs: {output_dir}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val = run_epoch(model, loaders["val"], criterion, device)
        history.append({"epoch": epoch, "train": train, "val": val})
        if tracking:
            tracking.log_metrics({
                f"{split}_{key}": values[key]
                for split, values in (("train", train), ("val", val))
                for key in ("loss", "accuracy", "macro_f1")
            }, step=epoch)
        print(f"Epoch {epoch}/{args.epochs} | train loss {train['loss']:.4f} | val macro F1 {val['macro_f1']:.4f}", flush=True)
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_epoch = epoch
            torch.save({
                "architecture": args.architecture,
                "initial_weights": weights.name if weights else None,
                "label_map": LABEL_MAP,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
            }, checkpoint)

    metrics = {
        "config": vars(args),
        "device": str(device),
        "best_epoch": best_epoch,
        "history": history,
    }
    report = output_dir / "metrics.json"
    report.write_text(
        json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
    )
    if tracking:
        tracking.log_metric("best_val_macro_f1", best_f1, step=best_epoch)
        tracking.log_param("best_epoch", best_epoch)
        log_training_outputs(tracking, checkpoint, report)
    print(f"Best validation macro F1 {best_f1:.4f} at epoch {best_epoch}: {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
