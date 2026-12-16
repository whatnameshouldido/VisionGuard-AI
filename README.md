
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

## Run the single-image inspection API

From the repository root, install the API dependencies and set up PostgreSQL and
Redis. Set the same database URL, Redis URL, and shared upload directory for the
API and Worker. Replace the example database credentials before running this:

```powershell
python -m pip install -r requirements-api.txt
$env:VISIONGUARD_DATABASE_URL = 'postgresql+psycopg://user:password@127.0.0.1:5432/visionguard'
$env:VISIONGUARD_REDIS_URL = 'redis://127.0.0.1:6379/0'
$env:VISIONGUARD_UPLOAD_DIR = Join-Path (Get-Location) 'artifacts/inspection_uploads'
python -m alembic upgrade head
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a Linux or WSL environment configured for inference, run the Worker from the
repository root with the same settings. If the API and Worker run on different
hosts, configure reachable service addresses and mount the same upload volume
in both processes.

```bash
python -m celery -A worker.celery_app:celery_app worker --concurrency=1 --loglevel=INFO
```

The Worker loads and reuses `artifacts/training/mobilenet_v3_small_baseline/best.pt`.
Set `VISIONGUARD_CHECKPOINT` for a different local checkpoint, or
`VISIONGUARD_DEVICE` to `cpu` or `cuda` to override automatic selection.
Open the interactive API docs at `http://127.0.0.1:8000/docs` or run:

```powershell
curl.exe -F "image=@path/to/apple.jpg" http://127.0.0.1:8000/api/v1/inspections
```

The endpoint accepts one JPEG or PNG file up to 10 MiB in the multipart field
`image`. It saves a `PENDING` job and returns HTTP 202 with an inspection ID and
a `Location` header. Invalid images return 400,
oversized uploads 413, and missing image fields 422.

- `GET /api/v1/inspections/{id}` returns the current status, attempt count, and
  prediction fields once available. Missing IDs return 404.
- `GET /api/v1/inspections?limit=20&offset=0` lists jobs newest first.
  The limit accepts 1–100.

The Worker changes jobs from `PENDING` to `RUNNING`, then to `SUCCEEDED` or
`FAILED`. Transient inference errors return the job to `PENDING` for up to
three total attempts. Redis carries only the inspection ID. The original image
is temporarily held in shared storage and removed by the Worker after committing
a terminal status. PostgreSQL holds the status and result.

If publishing fails, the API can still return 202 after saving the job. After a
broker outage or terminated Worker, run the following with the same DB and Redis
settings to republish pending jobs and jobs with expired 10-minute leases:

```bash
python -m worker.requeue --limit 100
```

Republishing is an operator action. PostgreSQL makes the job claim conditional,
rejects writes from superseded attempts, and allows only one result per job.

### Submit a batch

Use the multipart field `images` once per file. A batch accepts 1–10 JPEG or PNG
files, each up to 10 MiB. If validation fails for any file, the entire submission
is rejected. Image validation errors include a zero-based `detail.file_index`.

```powershell
curl.exe -F "images=@path/to/first.jpg" -F "images=@path/to/second.png" http://127.0.0.1:8000/api/v1/inspection-batches
```

The response is HTTP 202 with a batch ID, individual inspection IDs, and a
`Location` header. Poll `GET /api/v1/inspection-batches/{id}` for status counts and
individual results in upload order. Use `(succeeded + failed) / total` for the
completed fraction. A finished batch reports `PARTIAL_FAILURE` when some jobs
succeeded and some failed. Individual inspections use the same workers and can
also be looked up by their original inspection URLs.

## Run the Streamlit inspection dashboard

Start the FastAPI server and Worker as described above. In a separate terminal
at the repository root, run:

```powershell
python -m pip install -r requirements-ui.txt
$env:VISIONGUARD_API_URL = 'http://127.0.0.1:8000'
python -m streamlit run app/views/inspection_dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501` and select one or more apple images. One image uses
the single inspection API, and multiple images use the batch API. The dashboard
refreshes active inspections every two seconds and stops polling at a terminal
status. The link includes the current inspection or batch ID so that refreshing
the page reopens the same results. The progress bar counts both successes and
failures as completed, with separate outcome counts and a file-by-file table.

The **이력** view lists inspections newest first, 20 per page. Use **파일명 검색**
and **검사 상태** to search all stored records, then select an inspection and
click **검사 상세 열기**. The view includes individual jobs from batch uploads.
Timestamps are displayed in Korea Standard Time (KST).

The existing `GET /api/v1/inspections` endpoint accepts optional `status` and
`filename` filters alongside `limit` and `offset`. For example,
`/api/v1/inspections?status=SUCCEEDED&filename=apple&limit=20&offset=0`
lists successful jobs whose filenames contain `apple`, ignoring case.

### Automatic sorting

New successful inspections record the model prediction, automatic sorting decision,
and policy version together. Policy `v1` uses the model's predicted class score.

| Model prediction | Score | Automatic sorting |
| --- | --- | --- |
| Fresh | At least 95% | Pass candidate |
| Rotten | At least 90% | Reject candidate |
| Either class | Below its threshold | Review required |

These are initial operational thresholds. The scores are model outputs and have
not been calibrated as probabilities. When changing the thresholds or rules,
assign a new policy version. Previous results remain readable, and inspections
created before the policy was added show **미적용**.

After updating the code, run `python -m alembic upgrade head` against the API's
database and restart FastAPI and the Celery Worker. The **자동 선별** column appears
alongside **모델 예측** in Streamlit.
