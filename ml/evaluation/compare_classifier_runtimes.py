import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from ml.datasets.dataloader import build_dataloader
from ml.datasets.dataset_splitter import OUTPUT_DIR
from ml.training.classifier import load_classifier
from ml.training.tracking import sha256


INPUT = "image"
OUTPUT = "logits"
OPSET = 17


def export_onnx(model, example, destination: Path):
    torch.onnx.export(
        model, (example,), str(destination),
        input_names=[INPUT], output_names=[OUTPUT],
        opset_version=OPSET, dynamo=False,
    )
    onnx.checker.check_model(str(destination))


def classification_metrics(targets, predictions, label_map):
    labels = list(label_map.values())
    matrix = confusion_matrix(targets, predictions, labels=labels)
    rotten = labels.index(label_map["RottenApple"])
    fresh = labels.index(label_map["FreshApple"])
    return {
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(targets, predictions, labels=labels, average="macro", zero_division=0),
        "confusion_matrix": matrix.tolist(),
        "rotten_predicted_fresh": int(matrix[rotten, fresh]),
        "rotten_samples": int(matrix[rotten].sum()),
    }


def forward_times(model, session, images, warmup: int, iterations: int):
    feeds = [{INPUT: image.numpy()} for image in images]
    for index in range(warmup):
        sample = index % len(images)
        model(images[sample])
        session.run([OUTPUT], feeds[sample])

    times = {"pytorch": [], "onnx_runtime": []}
    for index in range(iterations):
        sweep, sample = divmod(index, len(images))
        calls = (
            ("pytorch", model, (images[sample],)),
            ("onnx_runtime", session.run, ([OUTPUT], feeds[sample])),
        )
        for backend, run, args in (calls if (sweep + sample) % 2 == 0 else reversed(calls)):
            start = perf_counter_ns()
            run(*args)
            times[backend].append((perf_counter_ns() - start) / 1_000_000)
    return {
        backend: {
            "mean_ms": float(np.mean(samples)),
            "median_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)),
        }
        for backend, samples in times.items()
    }


@torch.inference_mode()
def compare(checkpoint: Path, destination: Path, warmup: int, iterations: int):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model, metadata = load_classifier(checkpoint)
    data = list(build_dataloader("test", 1, 0, False))
    images = [image for image, _ in data]
    targets = [target.item() for _, target in data]
    export_onnx(model, images[0], destination)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(destination), sess_options=options, providers=["CPUExecutionProvider"])
    pytorch_logits = torch.cat([model(image) for image in images])
    onnx_logits = torch.from_numpy(np.concatenate([
        session.run([OUTPUT], {INPUT: image.numpy()})[0] for image in images
    ]))
    pytorch_predictions = pytorch_logits.argmax(dim=1).numpy()
    onnx_predictions = onnx_logits.argmax(dim=1).numpy()
    matches = int(np.count_nonzero(pytorch_predictions == onnx_predictions))

    return {
        "architecture": metadata["architecture"],
        "checkpoint_epoch": metadata["epoch"],
        "checkpoint_sha256": sha256(checkpoint),
        "test_manifest_sha256": sha256(OUTPUT_DIR / "test.csv"),
        "test_samples": len(data),
        "label_map": metadata["label_map"],
        "platform": platform.platform(),
        "pytorch_version": str(torch.__version__),
        "onnx_version": onnx.__version__,
        "onnx_runtime_version": ort.__version__,
        "onnx_provider": session.get_providers()[0],
        "onnx_opset": OPSET,
        "input_shape": list(images[0].shape),
        "dtype": str(images[0].dtype),
        "cpu_threads": 1,
        "warmup": warmup,
        "iterations": iterations,
        "pytorch_checkpoint_bytes": checkpoint.stat().st_size,
        "onnx_model_bytes": destination.stat().st_size,
        "pytorch": classification_metrics(targets, pytorch_predictions, metadata["label_map"]),
        "onnx_runtime": classification_metrics(targets, onnx_predictions, metadata["label_map"]),
        "matching_predictions": matches,
        "max_absolute_logit_difference": (pytorch_logits - onnx_logits).abs().max().item(),
        "max_absolute_probability_difference": (
            pytorch_logits.softmax(dim=1) - onnx_logits.softmax(dim=1)
        ).abs().max().item(),
        "forward_latency": forward_times(model, session, images, warmup, iterations),
    }


def main():
    parser = argparse.ArgumentParser(description="사과 분류 체크포인트의 PyTorch와 ONNX CPU 성능을 비교합니다.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=600)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("분류 체크포인트 파일을 확인해 주세요.")
    if args.warmup < 0 or args.iterations < 2:
        parser.error("워밍업은 0 이상, 측정 횟수는 2 이상이어야 합니다.")
    if args.output_dir.exists():
        parser.error("존재하지 않는 출력 경로를 지정해 주세요.")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    result = compare(args.checkpoint, args.output_dir / "classifier.onnx", args.warmup, args.iterations)
    report = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output_dir / "comparison.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
