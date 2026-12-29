import argparse
import os
from pathlib import Path

import torch
from PIL import Image

from ml.datasets.dataset_splitter import LABEL_MAP
from ml.inference.defect_detector import CLASS_NAMES
from ml.inference.export_classifier import export_onnx
from ml.training.classifier import DEFAULT_ARCHITECTURE, build_model


def write_classifier(directory: Path):
    model = build_model(DEFAULT_ARCHITECTURE).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier[-1].bias.copy_(torch.tensor([3.0, -3.0]))
    metadata = {"architecture": DEFAULT_ARCHITECTURE, "label_map": LABEL_MAP, "epoch": 0}
    source = directory / "ci-classifier.pt"
    torch.save({**metadata, "model_state_dict": model.state_dict()}, source)
    export_onnx(model, metadata, source, directory / "apple-classifier.onnx")


def write_detector(directory: Path):
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    # Relay the red and green channels into the two class logits of a real YOLO head.
    config = {
        "nc": 2,
        "backbone": [[-1, 1, "Conv", [8, 1, 32]]],
        "head": [[[0], 1, "Detect", [2]]],
    }
    network = DetectionModel(config, verbose=False).eval()
    head = network.model[-1]
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        for module in network.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.weight.fill_(1)
                module.running_mean.zero_()
                module.running_var.fill_(1)
        for layer in (network.model[0], *head.cv3[0][:2]):
            kernel = layer.conv.weight
            center = kernel.shape[-1] // 2
            for channel in range(2):
                kernel[channel, channel, center, center] = 1
        head.cv3[0][-1].bias.fill_(-6)
        for channel in range(2):
            head.cv3[0][-1].weight[channel, channel, 0, 0] = 200
        # A one-cell box on each side of the grid anchor.
        head.cv2[0][-1].bias.view(4, head.reg_max)[:, 1] = 12
        head.dfl.conv.weight.copy_(torch.arange(head.reg_max).view(1, -1, 1, 1))
    network.names = CLASS_NAMES
    config_file = directory / "ci-detector.yaml"
    import yaml

    config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    model = YOLO(str(config_file), task="detect", verbose=False)
    model.model = network
    model.save(str(directory / "apple-defects.pt"))


def main():
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic image and model files for CI.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(directory))
    os.environ["YOLO_OFFLINE"] = "true"
    torch.set_num_threads(1)
    torch.manual_seed(42)
    write_classifier(directory)
    write_detector(directory)
    for name, color in (("scratch.jpg", (255, 0, 0)), ("pest_damage.jpg", (0, 255, 0))):
        with Image.new("RGB", (128, 128), color) as image:
            image.save(directory / name)


if __name__ == "__main__":
    main()
