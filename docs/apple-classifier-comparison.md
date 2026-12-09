# 사과 분류 모델 비교

[EfficientNet-B0 기준 모델](./efficientnet-b0-baseline.md)과 MobileNetV3-Small을 비교한다. Small 변형을 선택한 이유는 검사 서비스에서 모델 파일 크기와 단일 이미지 추론 지연을 줄일 수 있는지 확인하기 위해서다.

## 비교 방법

- 두 모델 모두 ImageNet 가중치에서 시작해 전체 모델을 미세 조정했다. 원본 데이터 분할(학습 280장, 검증 60장, 테스트 60장), RGB 224×224 전처리, 학습 증강, AdamW, 학습률 0.0001, 배치 크기 8, 시드 42, 10에포크를 동일하게 적용했다.
- 모델별 체크포인트는 검증 Macro F1으로 선택했다. 동점에서는 먼저 도달한 에포크를 유지했다. 선택한 모델만 별도 테스트 평가에 사용했다.
- 기본 모델 선정에서는 부패 사과를 정상으로 분류한 건수를 먼저 본다. 이 수치가 같으면 Macro F1을 비교하고, 분류 성능이 같으면 지연 시간과 크기를 비교한다.

테스트 60장은 두 모델의 선택에도 사용했다. 선택 이후의 일반화 성능을 확인하려면 다른 카메라나 조명에서 촬영한 신규 데이터가 필요하다. 특히 부패 샘플은 30장이므로 한 건의 오분류가 부패를 정상으로 분류한 비율을 약 3.33%p 바꾼다.

## 측정 결과

| 지표 | EfficientNet-B0 | MobileNetV3-Small |
| --- | ---: | ---: |
| 선택된 에포크 | 1 | 2 |
| 선택 시 검증 Macro F1 | 1.0000 | 1.0000 |
| 테스트 정확도 | 98.33% (59/60장) | 100% (60/60장) |
| 테스트 Macro F1 | 98.33% | 100% |
| 실제 부패를 정상으로 분류 | 1/30장 (3.33%) | 0/30장 (0%) |
| 파라미터 수 | 4,010,110 | 1,519,906 |
| 체크포인트 크기 | 15.56 MiB | 5.92 MiB |
| CPU 순전파 중앙값 / P95 | 79.01 / 116.10 ms | 15.56 / 21.47 ms |
| GPU 순전파 중앙값 / P95 | 10.69 / 16.61 ms | 7.27 / 10.45 ms |

측정 환경은 AMD Ryzen 5 4600H, NVIDIA GeForce GTX 1650 Ti, PyTorch 2.7.1+cu118이다. 혼동 행렬은 행이 실제 클래스, 열이 예측 클래스이며 양쪽 모두 정상, 부패 순이다. EfficientNet-B0는 `[[30, 0], [1, 29]]`, MobileNetV3-Small은 `[[30, 0], [0, 30]]`이었다.

## 모델 선정

MobileNetV3-Small을 기본 학습 모델로 채택했다. 이번 비교에서 부패 오분류는 한 건 줄었고, 체크포인트는 약 62% 작았다. 모델 순전파 중앙값은 CPU에서 약 80%, GPU에서 약 32% 감소했다. 평가와 벤치마크는 체크포인트에 저장된 아키텍처를 읽기 때문에 기존 EfficientNet-B0 체크포인트도 재사용할 수 있다.

## 재현

저장소 루트에서 [README](../README.md#apple-classifier-training)에 따라 분할 파일을 준비한다. 각 학습 출력 디렉터리는 실행 전에 존재하지 않아야 한다.

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'artifacts/torch'
$baseline = 'artifacts/training/efficientnet_b0_baseline'
$candidate = 'artifacts/training/mobilenet_v3_small_baseline'
python -m ml.training.train_classifier --architecture efficientnet_b0 --epochs 10 --batch-size 8 --learning-rate 0.0001 --seed 42 --device cuda --output-dir $baseline
python -m ml.training.train_classifier --architecture mobilenet_v3_small --epochs 10 --batch-size 8 --learning-rate 0.0001 --seed 42 --device cuda --output-dir $candidate
python -m ml.evaluation.evaluate_classifier "$baseline/best.pt" --device cuda
python -m ml.evaluation.evaluate_classifier "$candidate/best.pt" --device cuda
python -m ml.evaluation.benchmark_classifier "$baseline/best.pt" "$candidate/best.pt" --device cpu
python -m ml.evaluation.benchmark_classifier "$baseline/best.pt" "$candidate/best.pt" --device cuda
```

벤치마크는 같은 검증 이미지의 전처리된 텐서 한 장을 각 모델에 입력한다. 워밍업 30회 뒤 200회를 측정하며 CUDA 연산이 완료될 때까지 기다린다. 중앙값과 P95는 모델 순전파 시간이며 디스크 읽기, 이미지 전처리, 장치 전송, API 응답 시간은 측정 범위 밖이다. CPU는 1스레드로 제한했다.
