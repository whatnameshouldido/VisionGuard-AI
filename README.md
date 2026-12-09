
# VisionGuard AI

AI-based Apple Quality Inspection and Management Platform

## Overview

VisionGuard AI is a computer vision-based platform
for inspecting visible apple defects and managing
inspection results.

## Main Features

- Single and batch image inspection
- AI-based apple quality classification
- Surface defect detection
- Asynchronous inspection processing
- Inspection history management
- Human review and sorting decisions
- Web-based management dashboard

## Tech Stack

- Python 3.11
- PyTorch
- FastAPI
- Streamlit
- PostgreSQL
- SQLAlchemy
- Redis
- Celery
- Docker
- GitHub Actions

## Architecture

Extended MVC Architecture with Service,
Repository, and Worker layers.

## Development Status

Currently under development.

## Apple classifier training

Run from the repository root with Python 3.11 and an environment containing
PyTorch, torchvision, Pillow, pandas, and scikit-learn. Put the original apple
images in `data/raw/apple_dataset/Original Image` and run the
[dataset analysis notebook](notebooks/01_dataset_analysis.ipynb) to generate
`artifacts/eda/image_metadata.csv`.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'artifacts/torch'
python -m ml.datasets.dataset_splitter
python -m ml.training.train_classifier --epochs 10 --batch-size 8
```

The splitter creates `data/processed/{train,val,test}.csv`. Training defaults to
ImageNet-pretrained MobileNetV3-Small and selects the checkpoint by validation
macro F1. Each run saves `best.pt` and the training and validation history in
`metrics.json` under `artifacts/training/`. The first run downloads pretrained
weights unless they are cached. Use `--no-pretrained` for an offline pipeline check.
Use `--architecture efficientnet_b0` to reproduce the baseline architecture.

Once the model settings and checkpoint are selected using validation metrics,
evaluate that checkpoint on the held-out test split. Replace `<run-dir>` with
the directory printed by training.

```powershell
python -m ml.evaluation.evaluate_classifier 'artifacts/training/<run-dir>/best.pt'
```

The evaluator saves `best.test.json` next to the checkpoint. The report includes
accuracy, macro F1, per-class metrics, the confusion matrix, and the rate of rotten
apples predicted as fresh.

See the [model comparison report](docs/apple-classifier-comparison.md) for the
selection results and latency benchmark, and the
[EfficientNet-B0 baseline report](docs/efficientnet-b0-baseline.md) for the baseline setup.

## Run a single-image prediction

Pass a JPEG or PNG image and a local trained checkpoint to the inference CLI.
Replace the example image path with your own file.

```powershell
python -m ml.inference.predict 'path/to/apple.jpg' --checkpoint 'artifacts/training/mobilenet_v3_small_baseline/best.pt'
```

The JSON output contains the predicted label, its softmax score (`confidence`),
both class scores, the model architecture, and `inference_ms`. The timer covers
the forward pass, softmax, and reading the scores back to the host. Load time,
image decoding, preprocessing, and input transfer are outside that measurement.
The confidence is a model score. The review policy can be defined separately.

For a long-running process, create an `AppleClassifier` from
`ml.inference.classifier` once, then call `predict` with a path or a seekable binary
stream. Predictions reuse the evaluation transform and loaded model.
