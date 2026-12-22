from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CLASS_NAMES = {0: "scratch", 1: "pest_damage"}
BOX_COLORS = {"scratch": "#2563eb", "pest_damage": "#d35400"}
CONFIDENCE_THRESHOLD = 0.25


@dataclass(frozen=True)
class Defect:
    label: str
    confidence: float
    box: tuple[float, float, float, float]


class AppleDefectDetector:
    def __init__(self, checkpoint: Path, device: str):
        with checkpoint.open("rb") as source:
            self.checkpoint_sha256 = file_digest(source, "sha256").hexdigest()
        from ultralytics import YOLO

        self.model = YOLO(str(checkpoint))
        if self.model.task != "detect" or self.model.names != CLASS_NAMES:
            raise ValueError("SSDA 긁힘·해충 피해를 학습한 탐지 체크포인트가 필요합니다.")
        self.device = 0 if device == "cuda" else "cpu"

    def predict(self, image: Image.Image) -> list[Defect]:
        result, = self.model.predict(
            image, imgsz=512, conf=CONFIDENCE_THRESHOLD, max_det=100,
            device=self.device, save=False, verbose=False,
        )
        boxes = result.boxes.cpu()
        defects = []
        for coords, score, class_id in zip(boxes.xyxyn.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
            x1, y1, x2, y2 = (min(1.0, max(0.0, value)) for value in coords)
            if x1 < x2 and y1 < y2:
                defects.append(Defect(CLASS_NAMES[int(class_id)], score, (x1, y1, x2, y2)))
        return defects


def draw_defects(image: Image.Image, defects: list[Defect]) -> Image.Image:
    preview = image.copy()
    preview.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    width, height = preview.size
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=max(14, min(width, height) // 44))
    line_width = max(2, min(width, height) // 250)
    for index, defect in enumerate(defects, start=1):
        x1, y1, x2, y2 = defect.box
        bounds = (round(x1 * (width - 1)), round(y1 * (height - 1)),
                  round(x2 * (width - 1)), round(y2 * (height - 1)))
        color = BOX_COLORS[defect.label]
        draw.rectangle(bounds, outline=color, width=line_width)
        text = str(index)
        _, _, text_width, text_height = draw.textbbox((0, 0), text, font=font, anchor="lt")
        left = max(0, min(bounds[0], width - text_width - 8))
        top = max(0, bounds[1] - text_height - 6)
        draw.rectangle((left, top, left + text_width + 8, top + text_height + 6), fill=color)
        draw.text((left + 4, top + 3), text, font=font, anchor="lt", fill="white")
    return preview
