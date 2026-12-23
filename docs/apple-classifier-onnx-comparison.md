# MobileNetV3-Small의 PyTorch와 ONNX Runtime 비교

검사 서비스의 MobileNetV3-Small 2에포크 가중치를 FP32 ONNX로 변환했다. AMD Ryzen 5 4600H와 Windows 10 환경에서 PyTorch 2.7.1과 ONNX Runtime 1.24.4의 CPU 실행을 비교했다. ONNX opset은 17이고 실행 공급자는 `CPUExecutionProvider`다.

## 평가 조건

- 기존 사과 테스트 분할 60장(정상 30장, 부패 30장)을 사용했다. 각 사진을 기존 검사 전처리 방식으로 RGB 224×224 텐서로 변환해 두 런타임에 동일하게 입력했다.
- 런타임마다 CPU 1스레드, 배치 크기 1로 30회 워밍업한 뒤 600회씩 측정했다. 같은 입력에서 두 런타임을 연속 실행하고 순서를 번갈아 바꿨다.
- 지연 측정은 전처리된 입력에서 모델의 로짓을 얻기까지의 시간이다. 이미지 파일 읽기, 전처리, 모델 로딩, API·작업 큐 응답 시간은 측정 범위 밖이다.

## 결과

| 지표 | PyTorch | ONNX Runtime |
| --- | ---: | ---: |
| 테스트 정확도 | 100% (60/60장) | 100% (60/60장) |
| 테스트 Macro F1 | 100% | 100% |
| 실제 부패를 정상으로 분류 | 0/30장 | 0/30장 |
| 평균 지연 | 11.73 ms | 3.67 ms |
| 지연 중앙값 | 11.16 ms | 3.45 ms |
| 지연 P95 | 15.98 ms | 4.84 ms |
| 모델 파일 크기 | 5.92 MiB | 5.81 MiB |

60장 모두 두 런타임의 판정이 일치했다. 클래스 확률의 최대 절대 차이는 약 0.00000182였다. 중앙값 기준으로 ONNX Runtime의 지연이 약 69% 줄었다. 이 결과는 기존 테스트 분할과 로컬 CPU 환경에서 측정한 값이다. 해당 분할은 [기본 분류 모델 비교](apple-classifier-comparison.md)에도 사용했다.

동일 조건의 두 번째 실행에서도 판정 60장이 일치했다. 지연 중앙값은 PyTorch 9.20 ms, ONNX Runtime 3.29 ms였다. 두 실행에서 중앙값의 비율은 약 2.8~3.2배였다.

## 재현

저장소 루트에서 학습 환경과 테스트 분할을 준비한 뒤 아래 명령을 실행한다. 출력 경로는 아직 존재하지 않는 디렉터리로 지정한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-onnx.txt
.\.venv\Scripts\python.exe -m ml.evaluation.compare_classifier_runtimes artifacts/training/mobilenet_v3_small_baseline/best.pt --output-dir artifacts/onnx/mobilenet-v3-small-cpu
```

`classifier.onnx`와 `comparison.json`이 생성된다. JSON에는 각 런타임의 정확도, Macro F1, 혼동 행렬, 예측 일치 수와 지연 통계, 소스 체크포인트와 테스트 목록의 SHA-256을 기록한다.
