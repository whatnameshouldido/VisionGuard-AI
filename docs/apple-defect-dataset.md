# 사과 표면 결함 탐지 데이터

첫 위치 탐지 실험의 데이터로 **SSDA v1.0.0**을 선정했다. 부사 사과 표면을 촬영한 이미지와 YOLO 경계 상자 라벨을 함께 제공한다. 공개 배포본의 라이선스는 CC BY 4.0이다. [Zenodo 배포본](https://zenodo.org/records/10957715) · [저자 데이터셋 저장소](https://github.com/nbngochan/Surface-Subtle-Defects-Apple)

기존 외관 분류 데이터는 이미지 전체를 정상과 부패로 분류하는 데 사용했다. 표면 결함 탐지에는 사진에서 결함이 있는 위치가 필요하다. SSDA 연구의 대상은 긁힘과 해충 피해다. [저자 논문](https://doi.org/10.1109/ACCESS.2024.3504399)

## 데이터 준비 및 검증

Zenodo에서 v1.0.0 압축 파일을 받아 `data/raw/ssda-v1/` 아래에 풀고, 압축을 푼 하위 폴더 중 `images/`와 `labels/`가 함께 있는 경로를 명령에 넣는다. 배포본에 게시된 MD5는 `86ad2aad9cbe1bdba8b85814a2cfe8c8`이다.

```powershell
python -m ml.datasets.audit_detection_dataset 'data/raw/ssda-v1/nbngochan-Surface-Subtle-Defects-Apple-71fc44f' --output artifacts/eda/ssda-audit.json
python -m ml.datasets.prepare_ssda 'data/raw/ssda-v1/nbngochan-Surface-Subtle-Defects-Apple-71fc44f' 'data/processed/ssda-v1'
```

검증 도구는 학습·검증 분할에서 이미지가 열리는지, 이미지와 라벨 이름이 대응하는지, 정규화된 경계 상자가 올바른 범위인지 확인한다. 같은 바이트를 가진 이미지는 SHA-256으로 찾아 분할 간 중복 여부를 기록한다. 원본 데이터와 검증 JSON은 로컬에 보관한다.

원본 검증 명령은 아래에 기록한 라벨 오류 때문에 종료 코드 `1`을 반환한다. 학습용 사본 생성 명령은 해당 좌표를 보정하고 재검증한다. 출력 폴더가 이미 있으면 새 경로를 지정한다.

## 배포본 확인 결과

| 분할 | 이미지 | 긁힘 상자 | 해충 피해 상자 |
| --- | ---: | ---: | ---: |
| 학습 | 568 | 500 | 716 |
| 검증 | 142 | 124 | 172 |
| 전체 | 710 | 624 | 888 |

표의 상자 수는 학습용 사본 기준이다. 배포 이미지 710장은 모두 1024×1024 RGB였다. 저자가 안내한 2448×2048은 촬영 단계의 해상도다. 실제 라벨의 클래스별 상자 수를 저자의 집계와 대조해 클래스 ID `0`을 긁힘, `1`을 해충 피해로 매핑했다. [저자 데이터셋 설명](https://github.com/nbngochan/Surface-Subtle-Defects-Apple) · [저자 논문 초고의 클래스별 집계](https://assets-eu.researchsquare.com/files/rs-4205600/v1_covered_5ca1cd7d-2085-42f9-b29d-e1830ae4d18b.pdf#page=8)

원본의 `labels/train/23945062_20211104_133557_241.txt` 6번째 상자는 아래쪽 경계를 약 2.14픽셀 넘었다. 학습용 사본에서만 아래쪽 경계를 이미지 끝에 맞추고 중심점과 높이를 다시 계산했다. 보정 후 라벨 누락·범위 오류·파일 해시 중복은 0건이다. 사본 생성 명령은 재검증을 마친 뒤 YOLO 설정 파일 `dataset.yaml`과 검증 결과 `audit.json`을 함께 저장한다.

빈 라벨 이미지와 별도 테스트 분할은 배포본에 없었다. 동일 사과를 다른 각도로 촬영한 경우는 파일 해시만으로 판별하기 어렵다. 첫 탐지 실험은 제공된 분할에서 비교 수치를 얻는 데 사용하고, 정상 사과의 오탐과 촬영 조건이 다른 이미지의 성능은 별도 데이터에서 확인한다.
