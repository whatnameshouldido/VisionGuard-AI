import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .classifier import AppleClassifier


def main():
    parser = argparse.ArgumentParser(description="Classify one JPEG or PNG apple image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        classifier = AppleClassifier(args.checkpoint, args.device)
        prediction = classifier.predict(args.image)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    print(json.dumps(asdict(prediction), indent=2))


if __name__ == "__main__":
    main()
