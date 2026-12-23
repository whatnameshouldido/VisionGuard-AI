import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ml.inference.onnx_classifier import INPUT, INPUT_SHAPE, OUTPUT
from ml.training.classifier import load_classifier
from ml.training.tracking import sha256


OPSET = 17


def export_onnx(model, metadata, source: Path, destination: Path):
    import onnx

    with TemporaryDirectory(dir=destination.parent) as work:
        temporary = Path(work) / destination.name
        torch.onnx.export(
            model, (torch.zeros(INPUT_SHAPE),), str(temporary),
            input_names=[INPUT], output_names=[OUTPUT],
            opset_version=OPSET, dynamo=False,
        )
        exported = onnx.load(str(temporary))
        onnx.helper.set_model_props(exported, {
            "architecture": metadata["architecture"],
            "label_map": json.dumps(metadata["label_map"]),
            "source_checkpoint_sha256": sha256(source),
        })
        onnx.checker.check_model(exported)
        onnx.save(exported, str(temporary))
        temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description="검사 작업자에서 쓸 사과 분류 ONNX 가중치를 생성합니다.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error("PyTorch 체크포인트 파일을 확인해 주세요.")
    if args.destination.exists():
        parser.error("존재하지 않는 ONNX 파일 경로를 지정해 주세요.")

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    model, metadata = load_classifier(args.checkpoint)
    export_onnx(model, metadata, args.checkpoint, args.destination)
    print(f"분류 ONNX 가중치 저장 · {args.destination}")


if __name__ == "__main__":
    main()
