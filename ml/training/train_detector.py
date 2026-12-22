import argparse
import json
from pathlib import Path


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
    args = parser.parse_args()
    if not args.data.is_file() or not args.weights.is_file():
        parser.error("데이터 YAML과 사전학습 가중치 파일을 확인해 주세요.")
    if min(args.epochs, args.image_size, args.batch_size) < 1:
        parser.error("에포크, 입력 크기, 배치 크기는 양수여야 합니다.")
    if args.output_dir.exists():
        parser.error("존재하지 않는 출력 경로를 지정해 주세요.")

    from ultralytics import YOLO

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    common = {
        "data": str(args.data.resolve()),
        "imgsz": args.image_size,
        "batch": args.batch_size,
        "device": args.device,
        "workers": 0,
        "plots": False,
    }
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
    print(f"검증 지표 저장: {destination}", flush=True)


if __name__ == "__main__":
    main()
