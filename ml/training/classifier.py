import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torchvision.models import efficientnet_b0

from ml.datasets.dataset_splitter import LABEL_MAP


def build_model(weights=None):
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABEL_MAP))
    return model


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
