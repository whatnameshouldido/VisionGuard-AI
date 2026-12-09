import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, efficientnet_b0, mobilenet_v3_small

from ml.datasets.dataset_splitter import LABEL_MAP
from ml.datasets.transforms import WEIGHTS


DEFAULT_ARCHITECTURE = "mobilenet_v3_small"
ARCHITECTURES = {
    "efficientnet_b0": (efficientnet_b0, WEIGHTS),
    "mobilenet_v3_small": (mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1),
}


def build_model(architecture, *, pretrained=False):
    constructor, weights = ARCHITECTURES[architecture]
    model = constructor(weights=weights if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(LABEL_MAP))
    return model


def load_classifier(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture")
    if architecture not in ARCHITECTURES or checkpoint.get("label_map") != LABEL_MAP:
        raise ValueError("Unsupported checkpoint architecture or label mapping.")
    model = build_model(architecture)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), checkpoint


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
