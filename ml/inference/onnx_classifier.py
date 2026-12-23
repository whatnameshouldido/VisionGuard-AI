import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import torch

from ml.datasets.dataset_splitter import LABEL_MAP
from ml.datasets.transforms import build_evaluation_transform
from ml.inference.classifier import Prediction, read_rgb, summarize_prediction
from ml.training.classifier import ARCHITECTURES


INPUT = "image"
OUTPUT = "logits"
INPUT_SHAPE = (1, 3, 224, 224)


class OnnxAppleClassifier:
    backend = "onnx_runtime"

    def __init__(self, checkpoint: Path):
        import onnxruntime as ort

        model = checkpoint.read_bytes()
        self.checkpoint_sha256 = sha256(model).hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.architecture = metadata.get("architecture")
        label_map = json.loads(metadata.get("label_map", "null"))
        if self.architecture not in ARCHITECTURES or label_map != LABEL_MAP:
            raise ValueError("VisionGuard 분류 모델의 아키텍처와 라벨 정보가 있는 ONNX 파일이 필요합니다.")
        inputs = [(value.name, value.type, value.shape) for value in self.session.get_inputs()]
        outputs = [(value.name, value.type, value.shape) for value in self.session.get_outputs()]
        if inputs != [(INPUT, "tensor(float)", list(INPUT_SHAPE))] or outputs != [
            (OUTPUT, "tensor(float)", [1, len(LABEL_MAP)]),
        ]:
            raise ValueError("VisionGuard 분류 모델의 ONNX 입력 또는 출력 형식이 올바르지 않습니다.")
        self.labels = sorted(label_map, key=label_map.__getitem__)
        self.transform = build_evaluation_transform()

    @torch.inference_mode()
    def predict(self, image_source: str | Path | BinaryIO) -> Prediction:
        with read_rgb(image_source) as image:
            batch = self.transform(image).unsqueeze(0).numpy()
        start = perf_counter()
        logits, = self.session.run([OUTPUT], {INPUT: batch})
        probabilities = torch.from_numpy(logits).softmax(dim=1)[0].tolist()
        return summarize_prediction(self.labels, probabilities, self.architecture, start)
