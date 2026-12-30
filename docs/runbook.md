# VisionGuard AI 실행·재현 가이드

[프로젝트 소개로 돌아가기](../README.md)

## 실행 방법

### Docker Compose로 실행

Linux 컨테이너를 실행할 수 있는 Docker Engine과 Compose가 필요합니다. 검사 분류에 쓸 `artifacts/models/apple-classifier.onnx`를 준비합니다. 파일이 없다면 아래 3단계의 가중치 변환 명령으로 만들 수 있습니다.

```powershell
docker compose up --build -d --wait
docker compose ps --all
```

PostgreSQL과 Redis가 준비되면 Alembic으로 DB를 갱신하고, API와 작업자가 준비된 뒤 Streamlit을 시작합니다. [검사 화면](http://127.0.0.1:8502/) · [API 문서](http://127.0.0.1:8001/docs)

표면 결함 탐지도 사용하려면 YOLOv8n 가중치를 `artifacts/models/apple-defects.pt`에 두고 실행 전에 환경 변수를 지정합니다.

```powershell
$env:VISIONGUARD_COMPOSE_DEFECT_CHECKPOINT = '/models/apple-defects.pt'
docker compose up --build -d --wait
```

모델 디렉토리는 읽기 전용으로 연결합니다. DB, Redis와 검사 이미지는 각 Docker 볼륨에 저장하며 `docker compose down`으로 컨테이너를 종료해도 볼륨에 남습니다. 네이티브 실행 환경이 같은 포트를 사용 중이면 `VISIONGUARD_API_PORT`와 `VISIONGUARD_DASHBOARD_PORT`로 Compose의 호스트 포트를 변경할 수 있습니다.

서비스 시작 상태는 `docker compose ps --all`, 상세 로그는 `docker compose logs migrate api worker dashboard`로 확인합니다. 로컬 PostgreSQL 초기화 비밀번호를 변경하려면 첫 실행 전에 영문·숫자·하이픈으로 된 `VISIONGUARD_DB_PASSWORD`를 지정합니다. [Compose 시작 순서](https://docs.docker.com/compose/how-tos/startup-order/)

#### 새 환경에서 실행 검증

저장소 루트에서 위 경로의 ONNX와 YOLOv8n 가중치를 준비합니다. 새 프로젝트 이름과 별도 포트를 사용하면 기존 검사 환경을 켜 둔 채 빈 DB와 볼륨에서 점검할 수 있습니다.

```powershell
$project = 'visionguard-predeploy-' + (Get-Date -Format 'yyyyMMddHHmmss')
$env:VISIONGUARD_API_PORT = '8011'
$env:VISIONGUARD_DASHBOARD_PORT = '8512'
$env:VISIONGUARD_COMPOSE_DEFECT_CHECKPOINT = '/models/apple-defects.pt'

docker compose -p $project config --quiet
docker compose -p $project up --build -d --wait --wait-timeout 180
docker compose -p $project ps --all
docker compose -p $project logs migrate
docker compose -p $project exec -T api python -m alembic current --check-heads
```

1. `migrate`가 종료 코드 0으로 끝나고 API·작업자·Streamlit이 준비 상태인지 확인합니다. `alembic current --check-heads`는 DB가 현재 코드의 최신 마이그레이션까지 적용됐는지 확인합니다.
2. [점검용 검사 화면](http://127.0.0.1:8512/)에서 JPEG 또는 PNG 사진 한 장을 선택하고 **검사 시작**을 누릅니다.
3. **검사 완료 · 1/1장 처리**가 표시되면 **파일별 결과**에서 판정, 모델 점수와 자동 선별을 확인합니다. 결함을 탐지한 사진은 **표면 결함 탐지**에서 번호가 붙은 상자와 점수를 확인합니다.
4. 결과 페이지를 새로고침하고 같은 검사 ID와 결과가 표시되는지 확인합니다. 점검을 마치면 `docker compose -p $project down`으로 컨테이너를 종료합니다.

GitHub Actions도 빈 PostgreSQL에서 마이그레이션 버전을 확인하고 Chromium에서 사진 선택, 검사 시작, 결과 표시와 새로고침을 검증합니다. 실행 상세의 **Artifacts**에서 `predeploy-browser` 화면을 확인할 수 있습니다. [검사 워크플로](https://github.com/whatnameshouldido/VisionGuard-AI/actions/workflows/inspection-ci.yml)

### 격리된 데모 모드 로컬 확인

`compose.demo.yaml`은 전용 PostgreSQL DB와 볼륨을 사용합니다. 아래 설정으로 로컬 Streamlit에서 세션별 이력과 업로드 한도를 확인할 수 있습니다. DB 암호는 URL에 쓸 수 있는 임의의 16진수로, 데모 키는 별도로 생성한 임의의 32자 이상 값으로 설정합니다.

```powershell
$env:VISIONGUARD_DEMO_DB_PASSWORD = 'replace-with-random-hex-password'
$env:VISIONGUARD_DEMO_KEY = 'replace-with-a-separate-random-64-character-key'
$env:VISIONGUARD_DASHBOARD_PORT = '8512'
docker compose -f compose.yaml -f compose.demo.yaml up --build -d --wait
```

[로컬 데모](http://127.0.0.1:8512/)에서 사진을 검사한 뒤 결과 URL을 새 탭에서 열어 세션 격리를 확인합니다. 첫 탭의 검사 이력과 결함 미리보기는 첫 탭에서 계속 조회할 수 있습니다. 새로고침으로 세션이 바뀌면 기존 결과 접근 권한도 사라집니다.

### 네이티브 실행

Python 3.11, 실행 중인 PostgreSQL과 Redis, 학습 체크포인트가 필요합니다. 원본 이미지와 가중치는 Git에 제외되어 있습니다. 가중치가 없다면 아래 [모델 학습](#모델-학습) 절차로 생성합니다.

### 1. 실행 환경 준비

Linux 또는 WSL에서 저장소를 내려받고 CPU 실행용 개발 환경을 준비합니다. PostgreSQL에 빈 데이터베이스를 만들고, Redis에 접속할 수 있는 상태에서 다음으로 넘어갑니다.

```bash
git clone https://github.com/whatnameshouldido/VisionGuard-AI.git
cd VisionGuard-AI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pillow pandas scikit-learn -r requirements-api.txt -r requirements-ui.txt
python -m pip install -r requirements-onnx.txt
```

### 2. 데이터베이스 갱신과 API 시작

주소와 접속 정보를 환경에 맞게 수정합니다. API와 작업자가 서로 다른 환경에서 실행된다면 두 프로세스 모두 같은 데이터베이스, Redis, 업로드 저장소에 접근할 수 있어야 합니다.

```bash
export VISIONGUARD_DATABASE_URL='postgresql+psycopg://user:password@127.0.0.1:5432/visionguard'
export VISIONGUARD_REDIS_URL='redis://127.0.0.1:6379/0'
export VISIONGUARD_UPLOAD_DIR="$PWD/artifacts/inspection_uploads"
python -m alembic upgrade head
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 3. 검사 작업자 시작

별도 터미널을 저장소 루트에서 열고 같은 가상환경을 활성화합니다. 2단계의 환경 변수 세 개를 같은 값으로 설정합니다. 처음 실행할 때 아래 변환 명령으로 분류 ONNX 가중치를 만든 뒤 작업자를 실행합니다.

```bash
source .venv/bin/activate
python -m ml.inference.export_classifier artifacts/training/mobilenet_v3_small_baseline/best.pt artifacts/models/apple-classifier.onnx
export VISIONGUARD_DEVICE=cpu
python -m celery -A worker.celery_app:celery_app worker --concurrency=1 --loglevel=INFO
```

분류 작업자는 기본적으로 CPU ONNX Runtime을 사용합니다. 변환한 파일이 다른 위치에 있다면 `VISIONGUARD_ONNX_CHECKPOINT`를 지정하세요. 기존 PyTorch 가중치로 실행하려면 `VISIONGUARD_CLASSIFIER_BACKEND=pytorch`를 설정하고 필요하면 `VISIONGUARD_CHECKPOINT`를 지정합니다.

### 4. Streamlit 화면 시작

또 다른 터미널을 저장소 루트에서 열고 화면을 실행합니다. 브라우저에서 [검사 화면](http://127.0.0.1:8501/)을 열어 사진을 업로드합니다. [API 문서](http://127.0.0.1:8000/docs)도 확인할 수 있습니다.

```bash
source .venv/bin/activate
export VISIONGUARD_API_URL='http://127.0.0.1:8000'
python -m streamlit run app/views/inspection_dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

<details>
<summary>Windows PowerShell에서 직접 실행</summary>

저장소 루트에서 `py -3.11 -m venv .venv`로 가상환경을 만듭니다. 위 설치 명령의 `python` 대신 `.\.venv\Scripts\python.exe`를 사용합니다. PostgreSQL·Redis가 실행 중인 상태에서 아래 세 명령 묶음을 각각 다른 PowerShell 창에서 실행합니다.

```powershell
$env:VISIONGUARD_DATABASE_URL = 'postgresql+psycopg://user:password@127.0.0.1:5432/visionguard'
$env:VISIONGUARD_REDIS_URL = 'redis://127.0.0.1:6379/0'
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
$env:VISIONGUARD_DATABASE_URL = 'postgresql+psycopg://user:password@127.0.0.1:5432/visionguard'
$env:VISIONGUARD_REDIS_URL = 'redis://127.0.0.1:6379/0'
$env:VISIONGUARD_DEVICE = 'cpu'
# 최초 실행 시 한 번 변환합니다.
.\.venv\Scripts\python.exe -m ml.inference.export_classifier artifacts/training/mobilenet_v3_small_baseline/best.pt artifacts/models/apple-classifier.onnx
.\.venv\Scripts\python.exe -m celery -A worker.celery_app:celery_app worker --pool=solo --concurrency=1 --loglevel=INFO
```

```powershell
$env:VISIONGUARD_API_URL = 'http://127.0.0.1:8000'
.\.venv\Scripts\python.exe -m streamlit run app/views/inspection_dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

같은 저장소에서 실행하면 기본 업로드·체크포인트 경로를 공유합니다. 업로드 경로를 바꿀 때는 두 창의 `VISIONGUARD_UPLOAD_DIR`을 같은 위치로 지정하세요. `VISIONGUARD_API_URL`에는 FastAPI 포트를 넣고, 브라우저에서는 Streamlit 포트를 엽니다. Windows의 단일 프로세스 작업자는 로컬 검증에 사용했으며, 일반적인 작업자 실행 환경은 Linux 또는 WSL입니다.

</details>

### 표면 결함 탐지 켜기

[YOLOv8n 기준 실험](apple-defect-baseline.md)에서 생성한 가중치가 필요합니다. 작업자의 가상환경에 `python -m pip install -r requirements-detection.txt`로 탐지 의존성을 설치하고, 작업자 시작 전에 아래 환경 변수를 설정합니다. 기본 검사만 사용할 때는 이 환경 변수를 생략합니다.

```bash
export VISIONGUARD_DEFECT_CHECKPOINT="$PWD/artifacts/detection-experiment/ssda-yolov8n-baseline/train/weights/best.pt"
```

```powershell
$env:VISIONGUARD_DEFECT_CHECKPOINT = (Resolve-Path 'artifacts/detection-experiment/ssda-yolov8n-baseline/train/weights/best.pt').Path
```

기존 환경에서는 2단계의 마이그레이션을 실행하고 API, 작업자, Streamlit을 다시 시작합니다. 새로 사진을 검사한 뒤 상세 화면의 **표면 결함 탐지**에서 파란색 긁힘 상자와 주황색 해충 피해 상자를 확인합니다. 일괄 검사에서는 파일을 선택해 상세 결과를 엽니다.

탐지 점수 기준은 25%이며 자동 선별에는 기존 정상·부패 분류 점수를 사용합니다. 작업자가 처리한 원본 임시 파일은 정리하고, 결함이 발견된 경우 번호가 붙은 JPEG를 공유 업로드 저장소의 `defect_previews/`에 보관합니다. 이 폴더를 유지하면 이력에서도 같은 상자를 볼 수 있습니다.

## 모델 학습

1. 사과 원본 사진을 `data/raw/apple_dataset/Original Image/FreshApple/`과 `data/raw/apple_dataset/Original Image/RottenApple/`에 넣습니다. 모델 비교에는 각 클래스 200장, 총 400장의 원본을 사용했습니다.
2. `python -m pip install jupyter matplotlib seaborn ImageHash`로 분석 도구를 설치합니다. [데이터 분석 노트북](../notebooks/01_dataset_analysis.ipynb)의 `PROJECT_ROOT`를 자신의 저장소 절대 경로로 바꾸고 셀을 실행해 `artifacts/eda/image_metadata.csv`를 생성합니다.
3. 저장소 루트에서 아래 명령을 실행합니다. 같은 출력 디렉토리에 이미 학습 결과가 있다면 다른 경로를 지정합니다.

```bash
python -m ml.datasets.dataset_splitter
python -m ml.training.train_classifier --epochs 10 --batch-size 8 --output-dir artifacts/training/mobilenet_v3_small_baseline
python -m ml.evaluation.evaluate_classifier artifacts/training/mobilenet_v3_small_baseline/best.pt
```

원본을 학습·검증·테스트에 70:15:15로 분리하고, 학습 데이터에만 증강을 적용합니다. MobileNetV3-Small을 ImageNet 사전학습 가중치로 초기화한 뒤 검증 Macro F1으로 체크포인트를 고릅니다. 별도 평가 명령이 테스트 결과를 `best.test.json`에 기록합니다. 처음 학습할 때는 사전학습 가중치 다운로드가 필요합니다. 기준 모델을 재현하려면 `--architecture efficientnet_b0`를 지정합니다. [기준 실험 보고서](efficientnet-b0-baseline.md)

추론만 확인하려면 학습 가중치와 이미지 경로를 넣어 다음 명령을 실행합니다.

```bash
python -m ml.inference.predict 'path/to/apple.jpg' --checkpoint 'artifacts/training/mobilenet_v3_small_baseline/best.pt'
```

### MLflow 학습 이력

학습용 가상환경에 `requirements-tracking.txt`를 설치하고 학습 명령 끝에 `--mlflow`를 붙이면 한 번의 학습이 MLflow 실행 한 건으로 저장됩니다. 기본 저장 위치는 `artifacts/mlflow.db`이며, 터미널에 출력된 실행 ID로 기록을 찾을 수 있습니다. [MLflow 로컬 데이터베이스 안내](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/)

| 실험 | 설정 | 지표 | 결과 파일 |
| --- | --- | --- | --- |
| `visionguard-classifier` | 모델, 초기 가중치, 학습률, 배치 크기, 시드, 장치, 학습·검증 CSV 해시와 이미지 수 | 에포크별 손실·정확도·Macro F1, 최적 에포크와 검증 Macro F1 | `best.pt`, `metrics.json` |
| `visionguard-detector` | 초기 가중치, 입력 크기, 배치 크기, 시드, 장치, 데이터 YAML 해시 | 에포크별 손실·정밀도·재현율·mAP, 최적 가중치의 전체·클래스별 검증 지표 | `best.pt`, `results.csv`, `validation_metrics.json` |

두 실험 모두 `checkpoint_sha256` 태그에 선택된 가중치의 전체 해시를 기록합니다. 이 값은 검사 상세의 가중치 버전과 비교할 수 있습니다. 분류 모델의 테스트 분할 평가는 기존 평가 명령에서 별도로 실행합니다.

저장소 루트에서 아래 PowerShell 명령을 실행합니다. 기존 학습 결과가 있는 디렉토리를 사용한다면 `--output-dir`에 새 경로를 지정하세요. 탐지 모델은 [YOLOv8n 학습 명령](apple-defect-baseline.md) 끝에 `--mlflow`를 붙이면 동일하게 기록됩니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-tracking.txt
.\.venv\Scripts\python.exe -m ml.training.train_classifier --epochs 1 --device cpu --no-pretrained --mlflow
.\.venv\Scripts\python.exe -m mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///artifacts/mlflow.db
```

[MLflow 화면](http://127.0.0.1:5000/)에서 실험과 실행을 열고 **Parameters**에서 설정을, **Metrics**에서 지표와 에포크별 추이를, **Artifacts**에서 가중치와 보고서를 확인합니다. `--mlflow` 옵션을 생략하면 기존 방식대로 출력 디렉토리에 학습 결과를 저장합니다.

### PyTorch와 ONNX Runtime 비교

동일한 MobileNetV3-Small 가중치와 테스트 60장으로 비교했다. 두 런타임의 분류가 모두 일치했으며, 로컬 CPU 1스레드에서 모델 추론 지연 중앙값은 PyTorch 11.16 ms, ONNX Runtime 3.45 ms였다. [측정 조건과 재현 명령](apple-classifier-onnx-comparison.md)

## 검사 API

| 요청 | 기능 |
| --- | --- |
| `POST /api/v1/inspections` | `image` 필드로 사진 한 장 접수 |
| `POST /api/v1/inspection-batches` | `images` 필드를 반복해 여러 사진 접수 |
| `GET /api/v1/inspections/{id}` | 개별 검사 상태와 결과 조회 |
| `GET /api/v1/inspections/{id}/defect-preview` | 결함 상자가 표시된 JPEG 조회 |
| `GET /api/v1/models` | 검사에 사용한 가중치 버전과 검사 수 조회 |
| `GET /api/v1/inspection-batches/{id}` | 배치 진행률과 파일별 결과 조회 |
| `GET /api/v1/inspections` | 최신순 이력 조회, `status`·`filename`으로 검색, `limit`·`offset`으로 페이지 이동 |
| `GET /api/v1/inspections/{id}/reviews` | 담당자 재검토 이력을 최신 수정부터 조회 |
| `POST /api/v1/inspections/{id}/reviews` | 최종 판정·담당자·사유를 새 수정 기록으로 추가 |
| `GET /api/v1/dashboard/summary` | `date_from`·`date_to` 기간의 검사·선별·재검토 집계 |
| `GET /api/v1/inspection-exports` | 기간 또는 이력 검색 조건에 맞는 검사 기록을 CSV로 반환 |

아래 예제는 Compose의 기본 API 포트인 `8001`을 사용합니다.

```bash
curl -F 'image=@path/to/apple.jpg' http://127.0.0.1:8001/api/v1/inspections
curl -F 'images=@path/to/first.jpg' -F 'images=@path/to/second.png' http://127.0.0.1:8001/api/v1/inspection-batches
```

잘못된 이미지가 섞이면 배치 접수 전체를 거절합니다. 접수 후 일부 파일 처리에 실패하면 배치 상태는 `PARTIAL_FAILURE`가 되며 성공한 파일의 결과도 조회할 수 있습니다.

### 검사에 사용한 모델 버전

가중치 파일의 SHA-256을 버전 식별자로 사용합니다. 검사 상세에서 분류·탐지 가중치의 식별자를 펼쳐 볼 수 있고, 모델 목록 API는 기록된 버전을 최근 사용한 검사의 접수 시각순으로 보여줍니다. `limit`과 `offset`으로 목록을 나눠 조회할 수 있습니다.

새 ONNX 가중치를 쓰려면 작업자의 `VISIONGUARD_ONNX_CHECKPOINT`를 변경하고 재시작합니다. 새 검사 상세에는 실제 분류 런타임과 모델 파일의 해시가 표시됩니다. 변환한 ONNX 파일에는 변환에 사용한 PyTorch 체크포인트의 해시도 메타데이터로 저장됩니다. 이전 검사에는 당시 기록된 해시가 남으며, 분류 버전을 기록하기 전에 처리한 검사는 **분류 가중치 버전 기록 없음**으로 표시합니다. 탐지는 결함 0건도 실행했다면 1건으로 집계합니다.

### 자동 선별 정책

| 모델 예측 | 모델 점수 | 자동 선별 |
| --- | --- | --- |
| 정상 | 95% 이상 | 통과 후보 |
| 부패 의심 | 90% 이상 | 제외 후보 |
| 정상 또는 부패 의심 | 해당 기준 미달 | 재검토 |

정책 `v1`은 초기 모델 점수 기준입니다. 실제 운영 데이터로 점수 기준을 검증할 예정입니다. 성공한 검사는 모델 예측과 자동 선별 결과, 정책 버전을 함께 저장합니다. 정책 도입 이전에 처리한 검사는 화면에 **미적용**으로 표시합니다.

### 담당자 재검토

이력 화면에서 **재검토 대기만 보기**를 켜면 아직 담당자 판정이 없는 항목을 찾을 수 있습니다. 배치 결과에서도 재검토 대상의 개별 상세를 열 수 있습니다. 상세에서 **통과** 또는 **제외**를 선택하고 담당자 이름과 사유를 저장합니다. 수정할 때마다 이전 기록을 보존하고, 가장 최신 기록을 최종 판정으로 표시합니다. 담당자 이름은 화면에서 입력한 값을 기록합니다.

재검토 기록은 모델 예측, 자동 선별 결과, 정책 버전과 별도로 저장합니다. 저장 요청에는 화면에서 확인한 `expected_revision`을 보냅니다. 처음 등록할 때는 `0`을 보내며, 다른 담당자가 먼저 저장했다면 `409 Conflict`로 응답해 최신 판정을 보고 다시 결정할 수 있게 합니다.

기존 로컬 환경을 갱신할 때는 같은 데이터베이스 설정에서 `python -m alembic upgrade head`를 실행하고 FastAPI와 Streamlit을 다시 시작합니다.

### 검사 통계와 CSV 내보내기

**통계** 화면은 기본으로 최근 30일 동안 접수된 검사를 보여줍니다. 기간의 시작일과 종료일은 한국 표준시 기준으로 모두 포함합니다. 단일 검사와 일괄 검사에 속한 사진은 각각 검사 한 건으로 집계합니다. 일별 접수 건수, 현재 처리 상태, 성공한 검사의 자동 선별 결과, 최신 담당자 판정을 확인할 수 있습니다.

**통계**에서는 선택한 기간을, **이력**에서는 현재 적용한 파일명·상태·재검토 대기 조건을 사용합니다. **CSV 준비**를 누른 뒤 **CSV 내려받기**로 조건에 맞는 전체 기록을 저장합니다. 현재 페이지의 표시 건수와 관계없이 기록을 내보내며, 검사마다 모델 예측, 자동 선별 결과, 최신 담당자 판정과 사유를 한 행에 담습니다. 한국 표준시 시각과 UTF-8 BOM을 사용합니다.

## 검사 통합 테스트

테스트용 PostgreSQL과 Redis를 실행한 뒤 저장소 루트에서 아래 명령을 실행합니다. PostgreSQL 계정에는 임시 데이터베이스를 만들 권한이 필요합니다. 스위트는 실행마다 별도 데이터베이스, Redis 큐와 업로드 폴더를 사용합니다.

```powershell
$env:VISIONGUARD_TEST_POSTGRES = 'postgresql+psycopg://postgres@127.0.0.1:55439/postgres'
$env:VISIONGUARD_TEST_REDIS = 'redis://127.0.0.1:16389/0'
.\.venv\Scripts\python.exe -m unittest -v tests.test_inspection_integration
```

주소와 포트는 실행 중인 테스트 인스턴스에 맞춥니다. 실행에는 ONNX 및 탐지 의존성, 분류 ONNX 가중치, YOLOv8n 가중치와 SSDA 검증 사진이 필요합니다. 기본 경로가 다르면 `VISIONGUARD_TEST_ONNX`, `VISIONGUARD_TEST_DETECTOR`, `VISIONGUARD_TEST_SAMPLES`로 각각 파일 또는 사진 디렉터리를 지정합니다.

Streamlit의 업로드와 이력 위젯을 조작해 두 사진의 분류·결함 결과가 PostgreSQL에 저장되고, 상세 화면에서 결함 상자 이미지와 함께 다시 조회되는지 확인합니다. 손상 이미지, 확장자를 바꾼 GIF, 빈 파일, 10 MiB 초과 파일, 잘못된 파일이 섞인 일괄 업로드에서는 안내와 API 상태를 검증하고 검사 기록과 저장소에 변경이 없는지 검사합니다.

장애 복구 테스트는 큐 발행 오류와 일시적인 추론 오류를 주입하고, 작업자가 선점한 검사의 만료 시각을 조정해 중단 후 복구 조건을 재현합니다. `python -m worker.requeue`로 대기 중인 검사와 선점이 만료된 검사를 다시 보내고, 처리 완료된 검사에 중복 메시지를 보내도 결과가 한 건인지 확인합니다.

## GitHub Actions 검증

`main`에 푸시하거나 풀 리퀘스트를 열면 검사 통합 테스트를 실행합니다. 학습 원본과 가중치 없이 실행할 수 있도록 러너에서 합성 이미지와 테스트 전용 ONNX·YOLO 가중치를 생성합니다. 실행 목적은 모델 연결, 저장·조회, 오류 처리 검증입니다.

이어서 API·작업자용 이미지와 Streamlit 이미지를 빌드하고, 실제 Compose 서비스가 준비될 때까지 기다립니다. 검사 사진을 API에 올려 ONNX 분류, YOLO 탐지, 결함 미리보기의 조회를 확인합니다. 서비스 상태와 로그는 실행 결과에서 확인할 수 있습니다. [워크플로 실행 목록](https://github.com/whatnameshouldido/VisionGuard-AI/actions/workflows/inspection-ci.yml)

**ARM64 Compose 및 모델 검증** 작업은 Oracle Cloud Ampere A1과 같은 ARM64 명령어 집합에서 실행됩니다. 두 이미지의 아키텍처와 DB 마이그레이션을 확인하고, 합성 이미지를 각각 올려 ONNX 분류, YOLO 긁힘·해충 피해 탐지와 미리보기 JPEG를 검증합니다.

## PostgreSQL 백업과 복원

검사 DB의 `inspection.dump`와 검사 이미지 볼륨의 `uploads.tar.gz`를 함께 보관합니다. DB에는 검사 판정·점수·이력·결함 좌표가 있고, 볼륨에는 미리보기 JPEG와 아직 처리 중인 업로드 파일이 있습니다.

원본 환경에서 진행 중인 검사가 끝나면 쓰기 서비스만 멈추고 백업합니다. PostgreSQL 컨테이너는 실행 상태로 둡니다.

```powershell
docker compose -p visionguard stop dashboard api worker
python -m scripts.inspection_backup backup artifacts/backups/inspection-01 --project visionguard
docker compose -p visionguard up -d --wait
```

복원은 별도 Compose 프로젝트의 빈 PostgreSQL과 빈 업로드 볼륨에서 수행합니다. 같은 PC에서 원본도 켜 둘 수 있도록 복원 환경에는 다른 포트를 설정합니다. 백업과 동일한 Compose 이미지와 모델 디렉토리를 준비합니다.

```powershell
$env:VISIONGUARD_API_PORT = '8002'
$env:VISIONGUARD_DASHBOARD_PORT = '8503'
docker compose -p visionguard-restore up -d --wait postgres
python -m scripts.inspection_backup restore artifacts/backups/inspection-01 --project visionguard-restore
docker compose -p visionguard-restore up -d --wait
```

[복원 환경의 검사 화면](http://127.0.0.1:8503/)에서 이력으로 이동해 기존 검사 ID의 판정·점수와 결함 상자를 확인합니다. PostgreSQL 복원은 한 트랜잭션으로 실행되며, 파일 복원까지 성공한 뒤 서비스를 시작합니다. 파일 복원 단계에서 실패하면 새 빈 프로젝트에서 같은 백업으로 다시 실행합니다. [PostgreSQL 복원 옵션](https://www.postgresql.org/docs/16/app-pgrestore.html)
