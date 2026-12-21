import argparse
import json
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val")
BOX_TOLERANCE = 1e-6


def read_box(line):
    fields = line.split()
    if len(fields) != 5:
        raise ValueError("클래스 ID와 경계 상자 좌표 4개가 필요합니다.")
    class_id = int(fields[0])
    x, y, width, height = map(float, fields[1:])
    if class_id < 0 or not all(0 <= value <= 1 for value in (x, y, width, height)):
        raise ValueError("클래스 ID와 정규화 좌표 범위를 확인하세요.")
    if width <= 0 or height <= 0:
        raise ValueError("경계 상자의 너비와 높이는 양수여야 합니다.")
    for center, extent in ((x, width), (y, height)):
        if center - extent / 2 < -BOX_TOLERANCE or center + extent / 2 > 1 + BOX_TOLERANCE:
            raise ValueError("경계 상자가 이미지 범위를 벗어납니다.")
    return class_id


def audit_split(root, split, issues, image_hashes):
    image_dir = root / "images" / split
    label_dir = root / "labels" / split
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    labels = {path.stem: path for path in label_dir.glob("*.txt")}
    stats = {
        "images": len(images), "negative_images": 0, "image_sizes": Counter(),
        "image_modes": Counter(), "boxes_by_class_id": Counter(),
    }
    if not images:
        issues.append(f"{split}: 검사할 이미지가 없습니다.")
    seen_stems = set()
    for image_path in images:
        relative_path = image_path.relative_to(root).as_posix()
        if image_path.stem in seen_stems:
            issues.append(f"{relative_path}: 같은 이름의 이미지가 여러 개 있습니다.")
        seen_stems.add(image_path.stem)
        try:
            with Image.open(image_path) as image:
                stats["image_sizes"][f"{image.width}x{image.height}"] += 1
                stats["image_modes"][image.mode] += 1
                image.load()
            with image_path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            issues.append(f"{relative_path}: 이미지를 읽을 수 없습니다 ({error}).")
        else:
            image_hashes[digest].append((split, relative_path))

        label = labels.get(image_path.stem)
        if label is None:
            issues.append(f"{relative_path}: 대응하는 라벨 파일이 없습니다.")
            continue
        try:
            contents = label.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as error:
            issues.append(f"{label.relative_to(root).as_posix()}: 라벨을 읽을 수 없습니다 ({error}).")
            continue
        if not contents.strip():
            stats["negative_images"] += 1
        for number, line in enumerate(contents.splitlines(), 1):
            if line.strip():
                try:
                    stats["boxes_by_class_id"][read_box(line)] += 1
                except ValueError as error:
                    issues.append(f"{label.relative_to(root).as_posix()}:{number}: {error}")

    for orphan in sorted(labels.keys() - seen_stems):
        issues.append(f"{labels[orphan].relative_to(root).as_posix()}: 대응하는 이미지가 없습니다.")
    return stats


def audit_dataset(root):
    issues = []
    image_hashes = defaultdict(list)
    splits = {split: audit_split(root, split, issues, image_hashes) for split in SPLITS}
    duplicates = [paths for paths in image_hashes.values() if len(paths) > 1]
    return {
        "splits": splits,
        "issues": issues,
        "exact_duplicate_groups": [[path for _, path in paths] for paths in duplicates],
        "cross_split_duplicate_groups": [
            [path for _, path in paths] for paths in duplicates
            if len({split for split, _ in paths}) > 1
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="YOLO 이미지·라벨 쌍과 분할 간 중복을 검사합니다.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for split in SPLITS:
        for folder in ("images", "labels"):
            if not (args.dataset / folder / split).is_dir():
                parser.error(f"필수 디렉터리가 없습니다: {args.dataset / folder / split}")

    report = audit_dataset(args.dataset)
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return int(bool(report["issues"] or report["cross_split_duplicate_groups"]))


if __name__ == "__main__":
    raise SystemExit(main())
