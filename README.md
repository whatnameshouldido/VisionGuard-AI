# VisionGuard AI

**사과 사진을 올리면 정상·부패 의심을 분류하고, 긁힘과 해충 피해 위치를 표시하는 검사 도구입니다.** 검사 담당자는 여러 사진을 접수한 뒤 진행률과 파일별 결과를 확인하고, 판단이 애매한 건은 사유를 남겨 재검토할 수 있습니다.

[검사 화면](#검사-화면) · [검사 흐름](#검사-흐름) · [설계 결정](#설계-결정) · [실험과 검증](#실험과-검증) · [로컬 실행](#실행-방법)

## 검사 화면

![Streamlit에서 사과 사진을 업로드하고 분류 결과와 파란색 긁힘 상자, 주황색 해충 피해 상자를 확인하는 과정](docs/images/inspection-demo.gif)

학습한 MobileNetV3-Small(ONNX Runtime)과 YOLOv8n으로 SSDA 검증 사진 한 장을 검사했습니다. 로컬 Streamlit에서 사진을 접수하고 분류 결과, **파란색 긁힘 상자**, **주황색 해충 피해 상자**를 확인하는 과정을 약 9초로 편집했습니다. 표의 점수는 이 사진에 대한 모델 예측 점수입니다. [전체 성능 지표](#실험과-검증)

GIF에 사용한 사진은 Bui Ngoc Han Nguyen의 SSDA v1.0.0 검증 이미지 `23945063_20211025_204954_143.jpg`입니다. VisionGuard AI가 예측 상자를 추가했습니다. [원본 데이터](https://zenodo.org/records/10957715) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 검사 흐름

### 유스케이스

```mermaid
flowchart LR
    operator["검사 담당자"]
    operator --> upload["사진 접수 및 진행률 확인"]
    operator --> results["분류·선별 후보·결함 위치 확인"]
    operator --> review["재검토 판정과 사유 기록"]
    operator --> history["검사 이력 검색 및 CSV 저장"]
```

### 고객 여정 지도

| 단계 | 검사 담당자가 하는 일 | 화면에서 확인하는 결과 |
| --- | --- | --- |
| 접수 | JPEG·PNG 사진을 최대 10장, 장당 10 MiB까지 선택 | 검사 ID 또는 파일 형식·크기 오류 안내 |
| 대기·실행 | 진행 화면을 열어 처리 상태 확인 | 대기·실행·성공·실패 건수 |
| 결과 확인 | 파일별 분류와 선별 후보 확인 | 정상·부패 의심, 모델 점수, 긁힘·해충 피해 상자 |
| 판정·추적 | 재검토 대상의 판정과 사유 기록 | 최종 판정, 수정 이력, 기간별 통계와 CSV |

## 시스템 구조

```mermaid
flowchart LR
    ui["Streamlit"] -->|"사진 접수·상태 조회"| api["FastAPI"]
    api -->|"검사 ID 발행"| redis[("Redis 큐")]
    redis --> worker["Celery 작업자"]
    worker --> onnx["MobileNetV3-Small · ONNX Runtime"]
    worker --> yolo["YOLOv8n · 표면 결함 탐지"]
    api -->|"작업 등록·결과 조회"| db[("PostgreSQL")]
    worker -->|"상태·결과 저장"| db
    api <-->|"원본 저장·미리보기 조회"| files[("공유 이미지 볼륨")]
    worker <-->|"원본 읽기·미리보기 저장"| files
```

FastAPI가 사진을 검증하고 `202 Accepted`와 검사 ID를 반환합니다. 작업자는 큐에서 ID를 받아 외관 분류와 선택적으로 표면 결함 탐지를 실행합니다. Streamlit은 검사 중 2초 간격으로 상태를 조회합니다. 작업이 끝나면 원본 임시 파일을 정리하고, 탐지 결과가 있으면 상자를 그린 JPEG를 보관합니다.

## 설계 결정

| 문제 | 적용한 방식 |
| --- | --- |
| 사진이 많아도 빠르게 접수해야 함 | 접수와 추론을 Redis·Celery로 분리하고 PostgreSQL에 검사 상태를 기록했습니다. 배치의 각 사진은 별도 작업이라 일부가 실패해도 완료된 사진의 결과를 볼 수 있습니다. |
| 큐 오류로 작업이 누락되거나 중복될 수 있음 | PostgreSQL에서 작업을 조건부로 선점하고 성공 상태와 결과를 한 트랜잭션에 저장합니다. 발행에 실패하거나 작업자 선점이 만료된 검사는 같은 검사 ID로 재발행할 수 있습니다. |
| 판정 근거를 나중에 확인해야 함 | 가중치 해시, 자동 선별 정책 버전, 담당자 수정 이력을 저장합니다. 낮은 모델 점수의 검사는 사람의 재검토로 넘깁니다. |
| CPU에서 추론 지연을 줄여야 함 | MobileNetV3-Small을 ONNX로 변환한 뒤 같은 가중치와 테스트 사진에서 판정이 일치하는 것을 확인하고 기본 실행 환경에 적용했습니다. |

## 실험과 검증

| 검증 항목 | 결과 | 측정 범위 |
| --- | --- | --- |
| 정상·부패 분류 | MobileNetV3-Small **60/60장**, EfficientNet-B0 **59/60장** | 같은 테스트 분할 60장. 모델 선정에도 사용한 분할입니다. [모델 비교](docs/apple-classifier-comparison.md) |
| CPU 분류 추론 | 중앙값 **11.16 ms → 3.45 ms**, 판정 **60/60장 일치** | 동일 가중치, Ryzen 5 4600H CPU 1스레드. 첫 실행의 순전파 측정값이며 업로드·전처리는 측정 범위 밖입니다. [ONNX 비교](docs/apple-classifier-onnx-comparison.md) |
| 표면 결함 탐지 | **mAP50 66.53%**, **mAP50–95 32.29%** | SSDA 검증 142장. 긁힘 재현율은 36.29%였습니다. [YOLO 실험](docs/apple-defect-baseline.md) |
| 서비스 처리량 | CPU 작업자 1개에서 **7.4~7.9장/초**, 500장 부하의 접수 P95 **217.73 ms**, 사진별 완료 P95 **50.80초** | ONNX·YOLO를 함께 사용한 로컬 측정. 500장은 요청당 최대 10장으로 나눴습니다. [부하 측정 보고서](docs/inspection-throughput.md) |

GitHub Actions에서 잘못된 파일 거절, 중복 작업 처리, DB 백업·복원, Chromium 업로드와 결과 재조회, 다른 데모 세션의 결과 접근 차단을 검증했습니다. ARM64에서도 Compose를 띄우고 두 결함 유형의 탐지 결과와 미리보기 JPEG를 확인했습니다. CI에는 합성 이미지와 테스트용 가중치를 사용했습니다. [x86-64·ARM64 실행 결과](https://github.com/whatnameshouldido/VisionGuard-AI/actions/runs/52700445471)

## 디렉토리

| 위치 | 역할 |
| --- | --- |
| [app/views](app/views) · [app/controllers](app/controllers) | Streamlit 화면, FastAPI 접수·조회·보고서 |
| [app/services](app/services) · [app/repositories](app/repositories) | 검사 접수와 자동 선별 정책, PostgreSQL 조회와 상태 변경 |
| [worker](worker) | Celery 검사 작업과 재발행 |
| [ml/datasets](ml/datasets) · [ml/training](ml/training) · [ml/evaluation](ml/evaluation) · [ml/inference](ml/inference) | 데이터 분할, 모델 학습, 성능 측정, 서비스 추론 |
| [migrations](migrations) · [tests](tests) · [docs](docs) | Alembic 마이그레이션, 검증 코드, 실험 보고서 |

코드를 따라가려면 [화면의 업로드](app/views/inspection_dashboard.py) → [접수 API](app/controllers/inspections.py) → [DB 저장과 큐 발행](app/services/inspection_submission.py) → [추론 작업자](worker/tasks.py) 순서로 읽으면 됩니다.

## 실행 방법

Docker Engine과 Compose를 준비하고 학습한 분류 모델을 `artifacts/models/apple-classifier.onnx`에 둡니다. 가중치 생성과 YOLO 활성화, Windows PowerShell 실행 방법은 별도 가이드에 정리했습니다. [전체 실행·재현 가이드](docs/runbook.md)

```powershell
docker compose up --build -d --wait
docker compose ps --all
```

마이그레이션과 서비스 기동을 마치면 브라우저에서 [로컬 검사 화면](http://127.0.0.1:8502/) 또는 [API 문서](http://127.0.0.1:8001/docs)를 열 수 있습니다.

### 모델 학습

사과 사진 데이터 준비, 학습·검증·테스트 분할, 체크포인트 생성과 MLflow 기록은 [분류 학습](docs/runbook.md#모델-학습)과 [표면 결함 학습](docs/apple-defect-baseline.md#재현-방법)에 정리했습니다.

### 검사 통합 테스트

테스트용 PostgreSQL·Redis, 학습 가중치와 검사 사진을 설정한 뒤 로컬에서 통합 테스트를 실행할 수 있습니다. [테스트 실행 방법](docs/runbook.md#검사-통합-테스트)

[검사 API](docs/runbook.md#검사-api) · [PostgreSQL 백업·복원](docs/runbook.md#postgresql-백업과-복원) · [개발계획과 작업 기록](DEVELOPMENT_PLAN.md)
