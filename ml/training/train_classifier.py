import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torchvision.models import efficientnet_b0

from ml.datasets.dataloader import build_dataloaders
from ml.datasets.dataset_splitter import LABEL_MAP, PROJECT_ROOT, RANDOM_STATE
from ml.datasets.transforms import WEIGHTS


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    targets, predictions = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device)
            labels_device = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels_device)
            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            targets.extend(labels.tolist())
            predictions.extend(logits.detach().argmax(dim=1).cpu().tolist())

    classes = list(LABEL_MAP)
    class_ids = list(LABEL_MAP.values())
    report = classification_report(
        targets, predictions, labels=class_ids, target_names=classes,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=class_ids)
    rotten_count = matrix[1].sum()
    return {
        "loss": total_loss / len(targets),
        "accuracy": sum(p == t for p, t in zip(predictions, targets)) / len(targets),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {name: report[name] for name in classes},
        "confusion_matrix": matrix.tolist(),
        "rotten_predicted_fresh_rate": float(matrix[1, 0] / rotten_count) if rotten_count else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Train the apple appearance classifier.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--no-pretrained", action="store_true", help="Skip ImageNet initialization for offline checks.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or not 0 < args.learning_rate < float("inf"):
        parser.error("Use positive epochs, batch size and learning rate, and nonnegative workers.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable.")

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name if args.device == "auto" else args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    loaders = build_dataloaders(args.batch_size, args.num_workers, args.seed, device.type == "cuda")

    weights = None if args.no_pretrained else WEIGHTS
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABEL_MAP))
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    run_name = datetime.now(timezone.utc).strftime("efficientnet_b0_%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or PROJECT_ROOT / "artifacts" / "training" / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = output_dir / "best.pt"
    history = []
    best_f1 = -1.0

    print(f"Training on {device}. Outputs: {output_dir}", flush=True)
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val = run_epoch(model, loaders["val"], criterion, device)
        history.append({"epoch": epoch, "train": train, "val": val})
        print(f"Epoch {epoch}/{args.epochs} | train loss {train['loss']:.4f} | val macro F1 {val['macro_f1']:.4f}", flush=True)
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save({
                "architecture": "efficientnet_b0",
                "initial_weights": weights.name if weights else None,
                "label_map": LABEL_MAP,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
            }, checkpoint)

    best = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    test = run_epoch(model, loaders["test"], criterion, device)
    metrics = {"config": vars(args), "device": str(device), "best_epoch": best["epoch"], "history": history, "test": test}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Test accuracy {test['accuracy']:.4f} | test macro F1 {test['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
