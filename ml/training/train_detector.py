import argparse
import csv
import json
from pathlib import Path

from .tracking import log_training_outputs, sha256, training_run


EPOCH_METRICS = {
    "train/box_loss": "train_box_loss",
    "train/cls_loss": "train_cls_loss",
    "train/dfl_loss": "train_dfl_loss",
    "val/box_loss": "val_box_loss",
    "val/cls_loss": "val_cls_loss",
    "val/dfl_loss": "val_dfl_loss",
    "metrics/precision(B)": "val_precision",
    "metrics/recall(B)": "val_recall",
    "metrics/mAP50(B)": "val_map50",
    "metrics/mAP50-95(B)": "val_map50_95",
}


def render_metrics(metrics):
    boxes = metrics.box
    return {
        "overall": {
            "precision": float(boxes.mp),
            "recall": float(boxes.mr),
            "map50": float(boxes.map50),
            "map50_95": float(boxes.map),
        },
        "per_class": {
            metrics.names[int(class_id)]: {
                "precision": float(boxes.p[index]),
                "recall": float(boxes.r[index]),
                "map50": float(boxes.ap50[index]),
                "map50_95": float(boxes.ap[index]),
            }
            for index, class_id in enumerate(boxes.ap_class_index)
        },
    }


def main():
    parser = argparse.ArgumentParser(description="YOLO 표면 결함 탐지 모델을 학습하고 검증합니다.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlflow", action="store_true", help="MLflow에 학습 이력을 기록합니다.")
    args = parser.parse_args()
    if not args.data.is_file() or not args.weights.is_file():
        parser.error("데이터 YAML과 사전학습 가중치 파일을 확인해 주세요.")
    if min(args.epochs, args.image_size, args.batch_size) < 1:
        parser.error("에포크, 입력 크기, 배치 크기는 양수여야 합니다.")
    if args.output_dir.exists():
        parser.error("존재하지 않는 출력 경로를 지정해 주세요.")

    output = args.output_dir.resolve()
    with training_run(args.mlflow, "visionguard-detector", output.name) as tracking:
        train_detector(args, output, tracking)


def train_detector(args, output: Path, tracking):
    from ultralytics import YOLO, __version__
    from ultralytics.utils import SETTINGS

    # VisionGuard records the run. Disable Ultralytics autologging for this process only.
    dict.__setitem__(SETTINGS, "mlflow", False)
    output.mkdir(parents=True, exist_ok=False)
    common = {
        "data": str(args.data.resolve()),
        "imgsz": args.image_size,
        "batch": args.batch_size,
        "device": args.device,
        "workers": 0,
        "plots": False,
    }
    if tracking:
        tracking.log_params({
            "dataset_config": args.data.name,
            "dataset_yaml_sha256": sha256(args.data),
            "initial_weights": args.weights.name,
            "initial_weights_sha256": sha256(args.weights),
            "epochs": args.epochs,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "device": args.device,
            "seed": args.seed,
            "workers": common["workers"],
            "amp": False,
            "ultralytics_version": __version__,
        })
    model = YOLO(str(args.weights.resolve()))
    model.train(
        **common, project=str(output), name="train",
        epochs=args.epochs, seed=args.seed, amp=False, patience=0,
    )
    checkpoint = Path(model.trainer.best)
    metrics = YOLO(str(checkpoint)).val(
        **common, split="val", project=str(output), name="validation", half=False,
    )
    report = {
        "checkpoint": checkpoint.relative_to(output).as_posix(),
        "data": common["data"],
        "weights": args.weights.name,
        "epochs": args.epochs,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "device": args.device,
        "seed": args.seed,
        **render_metrics(metrics),
    }
    destination = output / "validation_metrics.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if tracking:
        results_csv = Path(model.trainer.save_dir) / "results.csv"
        with results_csv.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                row = {key.strip(): value for key, value in row.items()}
                tracking.log_metrics({
                    name: float(row[column]) for column, name in EPOCH_METRICS.items()
                }, step=int(row["epoch"]))
        best_metrics = {f"best_val_{key}": value for key, value in report["overall"].items()}
        for label, class_metrics in report["per_class"].items():
            best_metrics.update({f"best_val_{label}_{key}": value for key, value in class_metrics.items()})
        tracking.log_metrics(best_metrics)
        log_training_outputs(tracking, checkpoint, destination, results_csv)
    print(f"검증 지표 저장: {destination}", flush=True)


if __name__ == "__main__":
    main()
