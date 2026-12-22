# 사과 표면 결함 탐지 기준 실험

가벼운 YOLOv8n에 사전학습 가중치를 불러와 SSDA의 긁힘과 해충 피해를 탐지하도록 미세 조정한다. 실험용 의존성은 별도 요구 사항 파일로 관리한다. [데이터 준비와 라벨 검증](apple-defect-dataset.md) · [YOLOv8 모델 문서](https://docs.ultralytics.com/models/yolov8/)

## 실험 조건

| 항목 | 설정 |
| --- | --- |
| 데이터 | 보정한 SSDA v1.0.0, 학습 568장, 검증 142장 |
| 시작 가중치 | Ultralytics YOLOv8n 사전학습 가중치 |
| 학습 | 10에포크, 입력 512×512, 배치 4, 시드 42 |
| 실행 환경 | Windows, Python 3.11.9, PyTorch 2.7.1+cu118, Ultralytics 8.3.228, GTX 1650 Ti 4 GiB |
| 정밀도 | 학습·최종 검증 모두 FP32 |

## 검증 결과

검증 이미지 142장과 결함 상자 296개에서 평가했다. 9에포크의 검증 mAP50–95가 가장 높아 이때의 체크포인트를 선택했다. 아래 수치는 저장된 가중치를 다시 불러와 실행한 FP32 검증 결과다.

| 대상 | 정밀도 | 재현율 | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| 전체 | 76.07% | 58.55% | **66.53%** | **32.29%** |
| 긁힘 | 71.95% | 36.29% | 48.87% | 20.08% |
| 해충 피해 | 80.19% | 80.81% | 84.18% | 44.51% |

긁힘의 재현율이 해충 피해보다 44.52%p 낮았다. 현재 병목은 긁힘을 놓치는 경우이며, 위치를 엄격히 평가할수록 전체 mAP도 낮아졌다. 같은 검증 분할로 체크포인트를 선택하고 지표를 확인했다. 정상 사진과 별도 테스트 분할을 확보하면 정상 사과의 오탐과 다른 촬영 환경에서의 성능을 측정할 수 있다. [데이터 검증 보고서](apple-defect-dataset.md)

이 실험은 로컬 학습과 검증 단계다. Ultralytics 배포 조건은 [공급자 라이선스 안내](https://www.ultralytics.com/license)에서 확인할 수 있다.

## 재현 방법

PyTorch와 torchvision을 설치한 실험 환경에서 아래 명령을 실행한다. 데이터 경로에는 준비 단계가 생성한 `dataset.yaml`을 지정하고, 시작 가중치는 공식 배포본의 `yolov8n.pt`를 사용한다. 출력 경로는 새 디렉터리여야 한다. CPU만 사용할 경우 `--device cpu`를 지정할 수 있다. [공식 시작 가중치](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)

```powershell
python -m pip install -r requirements-detection.txt
python -m ml.training.train_detector --data data/processed/ssda-v1/dataset.yaml --weights artifacts/detection-experiment/pretrained/yolov8n.pt --output-dir artifacts/detection-experiment/ssda-yolov8n-baseline --epochs 10 --image-size 512 --batch-size 4 --device 0 --seed 42
```

학습 이력은 `train/results.csv`, 선택된 가중치는 `train/weights/best.pt`에 저장한다. 학습이 끝나면 해당 체크포인트를 불러와 검증 분할에서 평가하고, 전체 및 클래스별 정밀도·재현율·mAP를 `validation_metrics.json`에 기록한다.

이 문서의 수치는 경계 상자 위치를 평가한다. mAP50은 예측과 정답 상자의 겹침 비율 기준을 0.50으로 둔 평균 정밀도이며, mAP50–95는 0.50부터 0.95까지 여러 기준을 평균한 값이다. [Ultralytics 지표 설명](https://docs.ultralytics.com/modes/val/)
