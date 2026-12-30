# VisionGuard AI 개발계획

원본 문서는 [개발계획서 v1.2](./VisionGuard_AI_개발계획서_v1.2.docx)이며, 작성일은 2026년 11월 25일이다.

## 작업 규칙

- README와 앞으로 작성하는 프로젝트 설명 문서는 한국어로 작성한다. 코드, 명령어, 환경 변수, 경로, API 식별자와 기술·모델의 고유 이름은 원문 표기를 사용한다.
- 사용자가 같은 작업 방식이나 기준을 여러 번 요청하면, 이후 작업에서 재사용할 수 있도록 이 문서에 프로젝트 규칙으로 추가한다. 관련 규칙이 이미 있으면 해당 항목을 갱신한다.
- 규칙에는 적용 범위와 기대 결과를 짧게 적는다. 개별 작업에 한정된 요구는 해당 작업에 적용한다. 이후 사용자가 기준을 바꾸면 최신 요청에 맞춰 갱신한다.
- 이 저장소에서 작업으로 파일이 바뀌면, 변경 내용을 검토하고 완료된 작업 단위로 커밋한 뒤 현재 브랜치의 GitHub 원격에 푸시한다. 변경 사항이 없으면 커밋을 만들지 않는다.
- 커밋 Summary는 실제 변경 내용을 담은 짧고 자연스러운 제목으로 쓰고, `데이터 분할 파이프라인 구축`, `작업 규칙 추가`, `학습 검증 완료`처럼 명사형으로 끝낸다. Description에는 Summary와 동일한 문구를 그대로 넣는다.
- VisionGuard AI는 취업 포트폴리오용 프로젝트다. 작업할 때마다 사용자가 포트폴리오나 면접에서 직접 설명할 수 있도록 무엇이 바뀌었는지, 어떤 문제를 해결하는지, 어떻게 동작하는지 구체적으로 설명한다. 주요 파일과 코드 흐름을 짚고, 설계 선택이 결과에 영향을 준 경우 선택 이유와 트레이드오프도 설명한다.
- 검증한 방법과 결과를 함께 공유한다. 측정값에는 데이터 규모와 실행 조건을 붙이고, 확인이 필요한 한계와 남은 과제는 명확히 적는다.

## 목표와 MVP 범위

사과 RGB 이미지에서 정상 외관과 부패 의심 외관을 분류하고, 이미지 접수부터 검사 결과 저장, 자동 선별, 담당자 재검토까지 연결한다. 검사 범위는 사진에서 확인할 수 있는 외관 상태와 부패 징후로 한정한다.

- 단일·일괄 JPEG 및 PNG 업로드, 파일 크기·손상 여부 검증, 작업 상태 조회
- 예측 클래스·신뢰도·추론 시간 기록과 불확실한 결과의 재검토 처리
- 버전이 부여된 선별 정책을 적용해 통과 후보·재검토 대상·제외 후보로 분류
- 담당자의 최종 판정, 수정 사유, 검토자와 검토 시각 기록
- Streamlit에서 검사 진행률, 상세 결과, 이력 검색·필터, 통계, CSV 내보내기 제공

표면 결함 탐지는 MVP 안정화 이후 데이터셋의 라벨과 일정을 검토해 추진한다. YOLO 계열 모델로 데이터셋이 지원하는 결함의 유형, 위치(Bounding Box), 탐지 점수를 반환하고 시각화한다.

## 아키텍처

```text
Streamlit → FastAPI → Redis/Celery → PyTorch Worker
               ↕                          ↕
           PostgreSQL 및 이미지·모델 파일 스토리지
```

- Streamlit은 HTTP API를 호출한다. FastAPI는 인증·권한, 입력 검증, 검사 요청 접수 및 결과 조회를 담당한다.
- 검사 요청을 저장한 뒤 작업 큐에 작업 ID와 이미지 경로를 전달한다. Worker는 전처리·추론·후처리를 수행하고 결과를 저장한다.
- PostgreSQL을 검사 상태와 결과의 기준 저장소로 사용한다. 이미지와 모델 가중치는 파일 스토리지에 두고 DB에 경로와 해시를 기록한다.
- 애플리케이션 의존 방향은 View → Controller → Service → Repository → Model/DB로 둔다. Worker는 Service와 `ml/inference`를 이용한다.
- 작업 상태는 `PENDING → RUNNING → SUCCEEDED/FAILED`로 관리한다. 일시 오류는 제한적으로 재시도하고, 조건부 상태 갱신과 작업당 결과 하나를 보장하는 DB 제약으로 중복 저장을 막는다. 초기에는 미발행 `PENDING` 작업 재발행 절차를 두고, 고도화 시 transactional outbox를 검토한다.
- SQLAlchemy와 Alembic으로 ORM과 스키마 변경을 관리한다. 주요 엔티티는 사용자, 이미지, 검사 배치·작업·결과, 결함, 검토 기록, 선별 정책, 모델 버전, 감사 로그다.

### 주요 API

| 메서드 | 경로 | 기능 |
| --- | --- | --- |
| POST | `/api/v1/inspections` | 단일 검사 생성 |
| POST | `/api/v1/inspection-batches` | 일괄 검사 생성 |
| GET | `/api/v1/inspection-batches/{id}` | 일괄 검사 진행률 및 파일별 결과 조회 |
| GET | `/api/v1/jobs/{id}` | 작업 상태 조회 |
| GET | `/api/v1/inspections/{id}` | 검사 결과 조회 |
| GET | `/api/v1/inspections` | 검사 목록 조회 |
| POST | `/api/v1/inspections/{id}/reviews` | 검토 결과 등록 |
| GET | `/api/v1/dashboard/summary` | 검사 통계 조회 |
| GET | `/api/v1/inspection-exports` | 검사 기록 CSV 내보내기 |
| GET | `/api/v1/models` | 모델 버전 조회 |
| PUT | `/api/v1/sorting-policies/{id}` | 선별 정책 수정 |

## 데이터와 모델

1. Fresh and Rotten Fruits Dataset에서 사과 이미지를 사용한다. 데이터셋 라이선스, 라벨 품질, 중복 및 데이터 누수 위험을 확인한다.
2. 유효한 원본을 학습·검증·테스트로 분리한다. 현재 분할 코드는 클래스별 비율을 유지해 70:15:15로 나누도록 작성되어 있다. 증강은 학습 데이터에만 적용한다.
3. 입력 크기와 정규화를 통일하고, EfficientNet-B0를 기준 모델로 전이학습한다. MobileNetV3를 비교 모델로 사용한다.
4. 검증 데이터로 하이퍼파라미터를 조정하고, 독립 테스트셋에서 최종 평가한다. Accuracy, 클래스별 Precision·Recall·F1, 혼동 행렬, 부패 이미지를 정상으로 판정하는 비율을 기록한다.
5. 분류 성능, 평균·P95 추론 지연, 모델 크기와 메모리 사용량을 비교해 서비스 모델을 선정한다. 별도 촬영 이미지로 일반화 성능도 평가한다.

## 12주 일정

| 주차 | 작업 | 산출물 |
| --- | --- | --- |
| 1 | 요구사항·라벨 정의, 데이터셋 확보 및 샘플 분석 | 요구사항, 기능 명세, 데이터 분석 |
| 2 | 아키텍처·ERD·API·화면 설계 | 시스템 및 화면 설계 |
| 3 | 데이터 전처리, 기준 모델 학습 및 초기 평가 | 분류 모델 v1, 학습 코드, 평가 결과 |
| 4 | 비교 모델 학습, 오류 분석, 추론 모듈 구현 | 모델 비교 보고서, 추론 모듈 |
| 5 | FastAPI, PostgreSQL, 업로드 API, CRUD, 인증 | API 서버, DB 스키마, API 테스트 |
| 6 | Redis/Celery 작업 큐, 추론 Worker, 재시도 | 비동기 검사 백엔드 |
| 7 | Streamlit 업로드, 진행률, 결과 및 이력 화면 | 검사 UI |
| 8 | 선별 정책, 재검토, 수정 이력, 통계, CSV | 통합 MVP |
| 9 | 결함 데이터 검증 및 YOLO 실험 | 결함 탐지 실험 보고서 |
| 10 | 모델 버전 관리, MLflow, ONNX 비교 | 모델 관리 기능과 최적화 실험 |
| 11 | 통합 테스트, 장애 복구 및 처리량 측정 | 테스트·성능 보고서 |
| 12 | Docker Compose, GitHub Actions, 실행 검증 및 문서화 | 실행 환경, 기술 문서, 시연 영상 |

## 검증 및 배포

- 단일 이미지와 10·100·500장 일괄 요청에서 처리량, API 응답 시간과 P95 지연을 측정한다. 동기·비동기 방식과 Worker 수에 따른 성능을 비교한다.
- 잘못된 파일, 저장소·모델 오류, Worker 종료, 요청 중복, 권한 위반을 검증한다. 선별 정책 변경과 검토 이력이 저장되는지도 확인한다.
- Docker Compose에서 Dashboard, API, Worker, Redis, PostgreSQL과 마이그레이션을 실행한다. 서비스 준비 상태와 DB 백업·복원을 검증한다.
- GitHub Actions에서 Ruff, pytest, PostgreSQL·Redis 통합 테스트, 컨테이너 빌드를 실행한다. 초기 배포는 수동으로 진행하며 백업·마이그레이션·스모크 테스트를 포함한다.
- 정확도와 처리량 목표치는 기준 모델과 개발 환경에서 초기 측정을 마친 뒤 설정한다.

## 저장소 현황

2026년 12월 3일 기준으로 [데이터 분석 노트북](./notebooks/01_dataset_analysis.ipynb)에 이미지 1,872장 분석 결과가 있다. 원본은 정상·부패 각 200장이고, 나머지 1,472장은 증강 이미지다.

[분할 코드](./ml/datasets/dataset_splitter.py)로 학습 280장, 검증 60장, 테스트 60장의 CSV를 생성했다. 세 분할의 경로와 파일 해시가 모두 고유한 것을 확인했다. Dataset, 이미지 전처리, DataLoader를 연결했고 증강은 학습에만 적용한다.

[학습 코드](./ml/training/train_classifier.py)로 ImageNet 사전학습 EfficientNet-B0를 CUDA에서 1에포크 학습했다. 테스트 60장에서 정확도와 Macro F1은 각각 98.33%였고, 부패 이미지 30장 중 1장을 정상으로 분류했다. 이 수치는 파이프라인 검증 실행에서 얻었다. 체크포인트와 지표는 `artifacts/training/` 아래에 저장한다.

학습 명령은 학습·검증 분할만 열고, 검증 Macro F1으로 `best.pt`를 고른다. 테스트 평가는 모델 설정을 확정한 뒤 [별도 평가 명령](./ml/evaluation/evaluate_classifier.py)으로 실행하며, 체크포인트 옆에 `best.test.json`을 저장한다.

[EfficientNet-B0 기준 실험](./docs/efficientnet-b0-baseline.md)을 완료했다. 검증 Macro F1은 10에포크 모두 1.0000이었으며, 동점 규칙에 따라 1에포크 모델을 채택했다. 테스트 60장의 정확도와 Macro F1은 각각 98.33%였다.

[MobileNetV3-Small 비교 실험](./docs/apple-classifier-comparison.md)을 마치고 기본 학습 모델을 변경했다. 동일 테스트 60장에서 Macro F1은 100%였고 부패 사과 30장을 모두 분류했다. 같은 장치에서 측정한 단일 이미지 순전파가 더 빨랐고, 체크포인트는 약 62% 작았다.

[단일 이미지 추론 모듈](./ml/inference/classifier.py)을 구현했다. 체크포인트를 한 번 로드해 재사용하고, JPEG·PNG에 평가와 같은 전처리를 적용해 예측 라벨, 클래스별 점수, 모델 아키텍처, 추론 시간을 반환한다. [CLI](./ml/inference/predict.py)에서 즉시 확인할 수 있다.

[FastAPI 단일 검사 엔드포인트](./app/controllers/inspections.py)는 JPEG·PNG 한 장의 형식과 크기를 검증하고 `202 Accepted`와 검사 ID를 반환한다.

[PostgreSQL 스키마](./migrations/versions/0002_inspection_status.py)로 상태와 시도 횟수를 저장하고, [Celery Worker](./worker/tasks.py)가 Redis에서 검사 ID를 받아 공유 저장소의 이미지를 추론한다. 결과와 성공 상태는 한 트랜잭션으로 저장한다. 기존 검사들은 `SUCCEEDED`로 이관했으며 상세 조회와 최신순 목록에서 상태를 확인할 수 있다. 중복 전달은 조건부 작업 선점과 시도 번호로 처리하고, 발행 실패나 Worker 중단 뒤에는 [재발행 명령](./worker/requeue.py)으로 복구할 수 있다.

[일괄 검사 API](./app/controllers/inspections.py)가 JPEG·PNG 1~10장을 한 번에 접수한다. 이미지는 각각 기존 검사 작업으로 등록하며, 배치 ID로 상태별 건수와 업로드 순서에 따른 결과를 조회할 수 있다. 유효하지 않은 입력이 섞이면 배치 접수 전체를 거절한다. 처리 중 일부 파일이 실패하면 남은 파일의 검사는 계속 진행한다.

[Streamlit 검사 화면](./app/views/inspection_dashboard.py)에서 단일·일괄 업로드, 진행률 및 파일별 결과를 확인할 수 있다. 화면은 FastAPI를 통해서만 검사에 접근한다. 실행 중에는 상태를 2초마다 조회하고, 완료되면 자동 조회를 멈춘다. 현재 검사 ID를 URL에 남겨 새로고침 후에도 같은 검사를 조회할 수 있다.

Streamlit 이력 화면에서 저장된 단일·일괄 검사 작업을 최신순으로 탐색할 수 있다. FastAPI 목록 조회에 상태·파일명 필터를 추가했으며, 화면은 페이지별 결과를 받아 선택한 검사 ID의 상세 화면으로 연결한다.

[자동 선별 정책 v1](./app/services/sorting_policy.py)을 적용했다. 정상 예측 점수 95% 이상은 통과 후보, 부패 예측 점수 90% 이상은 제외 후보로 분류하고 나머지는 재검토 대상으로 남긴다. 초기 기준으로 정한 점수이며 운영 데이터에서 검증할 필요가 있다. 새 검사에는 모델 예측과 선별 결정, 정책 버전을 함께 저장하고 Streamlit 결과·이력에 표시한다.

담당자는 [Streamlit 검사 상세](./app/views/inspection_dashboard.py)에서 재검토 대상의 통과·제외 판정과 사유를 기록할 수 있다. 수정 번호를 확인해 동시 변경 시 오래된 판정이 반영되는 것을 막으며, [재검토 이력](./migrations/versions/0005_inspection_reviews.py)에 담당자 이름과 시각을 남긴다.

[검사 통계와 CSV API](./app/controllers/inspection_reports.py)를 연결했다. 한국 표준시의 접수일 기준으로 처리 상태, 자동 선별, 최신 재검토 판정을 집계하고 Streamlit 통계 화면에 표시한다. 통계 기간이나 이력 검색 조건에 맞는 전체 검사 기록을 CSV로 내려받을 수 있다.

[표면 결함 탐지 데이터](./docs/apple-defect-dataset.md)로 SSDA v1.0.0을 선정했다. 배포본 710장을 검증하고 범위를 벗어난 경계 상자 1개를 학습용 사본에서 보정했다.

[YOLOv8n 기준 실험](./docs/apple-defect-baseline.md)을 완료했다. 10에포크 학습 후 검증 mAP50–95로 9에포크 체크포인트를 선택했고, 검증 142장에서 mAP50 66.53%, mAP50–95 32.29%를 얻었다. 클래스별 지표와 재현 명령은 실험 보고서에 기록했다.

학습한 [YOLOv8n 탐지 모듈](./ml/inference/defect_detector.py)을 검사 작업자에 연결했다. 탐지를 켠 작업자는 분류와 함께 긁힘·해충 피해의 유형, 탐지 점수, 이미지에 대한 상대 좌표를 저장한다. 작업자가 파란색 긁힘 상자와 주황색 해충 피해 상자를 그려 저장하면, [Streamlit 검사 상세](./app/views/inspection_dashboard.py)에서 번호가 붙은 이미지와 상자별 탐지 점수를 표시한다. 탐지에 사용한 가중치의 SHA-256과 기준 점수를 남기고, 탐지 미실행과 탐지 결과 0건을 구분한다.

모델 버전 관리의 첫 단계로 분류 가중치의 SHA-256을 검사 성공 결과에 저장한다. [검사 상세](./app/views/inspection_dashboard.py)에서 분류·탐지 해시를 확인할 수 있고, `GET /api/v1/models`에서 성공한 검사에 기록된 가중치별 사용 횟수를 조회할 수 있다.

분류·결함 탐지 학습에 [MLflow 이력 기록](./docs/runbook.md#mlflow-학습-이력)을 연결했다. 학습 설정, 에포크별 지표, 선택된 체크포인트와 보고서를 실험별로 남기며, 체크포인트 SHA-256으로 검사에 쓰인 버전을 확인할 수 있다.

[MobileNetV3-Small의 PyTorch와 ONNX Runtime 실행 비교](./docs/apple-classifier-onnx-comparison.md)를 완료했다. 테스트 60장의 판정이 모두 일치했고, CPU 1스레드 단일 이미지 추론 지연 중앙값은 PyTorch 11.16 ms, ONNX Runtime 3.45 ms였다.

검사 작업자의 기본 사과 분류를 CPU ONNX Runtime으로 전환했다. ONNX 가중치 변환 명령을 추가하고 검사 결과에 실행 런타임과 사용한 모델 파일의 해시를 기록한다. PyTorch 분류 작업자는 환경 변수로 선택할 수 있다.

11주차 첫 작업으로 [검사 통합 테스트](./tests/test_inspection_integration.py)를 추가했다. Streamlit 파일 접수부터 FastAPI, Redis/Celery, ONNX 분류·YOLO 탐지, PostgreSQL 저장, 이력 상세 재조회까지 연결한다. 잘못된 입력 다섯 유형을 확인하고 거절된 요청이 검사 기록이나 업로드 파일을 남기지 않는지 검증한다.

같은 통합 테스트에 작업 큐 장애 복구를 추가했다. 발행 오류가 난 검사와 선점이 만료된 검사를 기존 ID로 재발행하고, 같은 메시지의 중복 처리와 일시적인 추론 오류 이후에도 결과가 한 건만 저장되는지 확인한다.

[검사 처리량과 지연](./docs/inspection-throughput.md)을 1·10·100·500장 부하에서 측정했다. 10장 제한에 맞춰 큰 부하는 요청을 나눴다. CPU 작업자 한 개의 처리량은 초당 7.43~7.92장이었고, 500장 부하에서 API 접수 P95는 217.73 ms, 사진별 완료 P95는 50.80초였다.

12주차 첫 작업으로 [Docker Compose 실행 구성](./compose.yaml)을 추가했다. PostgreSQL, Redis, Alembic, FastAPI, Celery, Streamlit의 시작 순서와 상태 확인을 구성하고, 업로드 파일과 결함 미리보기를 API와 작업자가 공유하도록 했다. Compose CLI 구성 검증을 완료했다.

[GitHub Actions 검사 워크플로](./.github/workflows/inspection-ci.yml)를 추가했다. 합성 이미지와 테스트 전용 가중치로 PostgreSQL·Redis 통합 테스트를 실행한 뒤, Docker 이미지 빌드, Compose 기동과 검사 결과 조회를 검증한다.

[PostgreSQL 백업·복원](./docs/runbook.md#postgresql-백업과-복원)을 추가했다. DB 덤프와 이미지 볼륨을 백업하고 별도 Compose 프로젝트에서 복원한다. GitHub Actions에서 원본과 복원 환경의 검사 상세, 이력, 결함 JPEG를 비교한다.

[새 환경 실행 검증](./docs/runbook.md#새-환경에서-실행-검증) 절차를 추가했다. 빈 DB로 Compose를 시작해 마이그레이션 완료와 최신 버전을 확인한 뒤, 실제 Chromium에서 Streamlit 사진 업로드, 결과 표시 및 같은 검사 ID의 새로고침을 검증한다.

[Lightsail 공개 데모 구성](./compose.demo.yaml)을 추가했다. 데모 전용 DB와 프로젝트 볼륨을 쓰고, 세션별 검사 상세·이력·미리보기 접근과 업로드 할당량을 서버에서 확인한다.

Oracle Cloud Always Free의 Ampere A1 배포를 준비하면서 GitHub Actions에 ARM64 Compose 검증을 추가했다. 이미지 아키텍처, 마이그레이션, ONNX 분류와 YOLO의 두 결함 유형을 확인한다.

공개 배포를 보류하고 포트폴리오 문서화에 집중한다. [README](./README.md)에 검사 화면, 시스템 구조, 설계 결정과 실험 결과를 정리하고, 명령과 상세 절차는 [실행·재현 가이드](./docs/runbook.md)에 보관한다.
