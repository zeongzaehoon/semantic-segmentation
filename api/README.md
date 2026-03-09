# AI Server - PyTorch Semantic Segmentation API

> TensorFlow 2.10.0 기반 시스템을 **PyTorch + FastAPI**로 전면 재설계한 농업 항공영상 분석 서버

## 주요 성과

### 1. Mean IoU 기반 정확도 향상
- 기존 U-Net 모델에 **Mean IoU(Intersection over Union) 평가 지표**를 적용하여 학습 품질을 정량적으로 모니터링
- 클래스별 IoU를 개별 측정 후 평균하여, 클래스 불균형 환경에서도 신뢰성 있는 성능 평가 달성

### 2. Single-Class → Multi-Class 분류 확장
- 이진 분류(도복/손실) 전용이었던 모델 구조를 **다중 클래스 분류(병해충 6종)**까지 지원하도록 확장
- TF에서 분리되어 있던 singleclass/multiclass 모델을 `n_classes` 파라미터 하나로 통합
- 손실 함수 자동 분기: `BCEWithLogitsLoss`(이진) / `CrossEntropyLoss`(다중)

### 3. 모델 경량화 및 전이 학습 구현
- **TorchScript**: `torch.jit.trace`로 Python 의존성 없는 C++ 배포 가능 모델 생성
- **ONNX Export**: TensorRT, OpenVINO, CoreML 등 다양한 런타임 지원
- **Transfer Learning**: 기학습 모델 가중치를 로드하여 새로운 작물/병해 유형에 빠르게 적용. Encoder 동결 옵션으로 소량 데이터에서도 효과적 학습

### 4. Lazy 연산 기반 메모리 최적화
- 타일링 시 generator 패턴 적용으로 대용량 항공영상(~10GB) 처리 시 **메모리 병목 최소화**
- `torch.no_grad()` 컨텍스트로 추론 시 그래디언트 메모리 해제
- `ReLU(inplace=True)`, `pin_memory=True` 등 PyTorch 메모리 최적화 기법 적용

## 시스템 구조

```
Client ──▶ Nginx ──▶ FastAPI (gunicorn + uvicorn)
                         │
                    Redis Queue (Sorted Set)
                         │
                    Worker Process ──▶ PyTorch U-Net ──▶ 결과 저장
```

## 프로젝트 구조

```
api-pytorch/
├── app/
│   ├── main.py              # FastAPI 엔드포인트 (ORJSONResponse)
│   ├── worker.py             # Redis 폴링 기반 예측 워커
│   ├── model.py              # U-Net (Conv + BN + ReLU, Skip Connection)
│   ├── data.py               # Dataset + DataLoader + 증강
│   ├── train.py              # 학습 루프 (ModelCheckpoint, EarlyStopping 수동 구현)
│   ├── transfer_learning.py  # 전이 학습 (Encoder 동결 옵션)
│   ├── optimize.py           # TorchScript / ONNX 변환 + 벤치마크
│   ├── utils.py              # 타일링, 결과 생성 (GeoTIFF/JSON/JPG)
│   ├── config.py             # 설정값 (dataclass, frozen)
│   └── schemas.py            # 요청/응답 스키마 (dataclass)
├── tests/
│   ├── conftest.py           # pytest fixtures
│   ├── test_model.py         # U-Net shape/출력 범위 검증
│   ├── test_data.py          # Dataset/타일링/필터 검증
│   ├── test_utils.py         # 이미지 처리 유틸 검증
│   ├── test_api.py           # FastAPI 엔드포인트 검증
│   └── test_optimize.py      # TorchScript/ONNX 변환 검증
├── Dockerfile
├── docker-compose.yml
├── gunicorn.conf.py
├── entry.sh
└── requirements.txt
```

## 기술 스택

| 구분 | TF 원본 | PyTorch 리팩토링 |
|------|---------|------------------|
| **프레임워크** | TensorFlow 2.10.0 | PyTorch 2.1.0 |
| **API** | Flask | FastAPI (async) |
| **JSON** | stdlib json | orjson (Rust 기반, 2~10x 빠름) |
| **서버** | gunicorn + Flask | gunicorn + uvicorn (ASGI) |
| **모델 형식** | H5 / SavedModel | state_dict (.pt) |
| **경량화** | TFLite (FP16) / TensorRT | TorchScript / ONNX |
| **데이터 파이프라인** | ImageDataGenerator | Dataset + DataLoader |
| **평가 지표** | - | Mean IoU |

## U-Net 아키텍처

```
Input (3, 256, 256)
  │
  ├─ Encoder 1: ConvBlock(3→32)   ─────────────────────── Skip ──┐
  ├─ MaxPool + Encoder 2: ConvBlock(32→64)  ──────── Skip ──┐    │
  ├─ MaxPool + Encoder 3: ConvBlock(64→128) ──── Skip ──┐   │    │
  ├─ MaxPool + Dropout + Encoder 4: ConvBlock(128→256) ──┐  │    │
  │                                                      │  │    │
  ├─ MaxPool + Dropout + Bottleneck: ConvBlock(256→512)  │  │    │
  │           + Dropout                                  │  │    │
  ├─ UpConv + Cat ── Decoder 4 + Dropout ────────────────┘  │    │
  ├─ UpConv + Cat ── Decoder 3 + Dropout ───────────────────┘    │
  ├─ UpConv + Cat ── Decoder 2 ──────────────────────────────────┘
  ├─ UpConv + Cat ── Decoder 1 ──────────────────────────────────┘
  │
  └─ Conv2d(1×1) → n_classes 채널 출력
     ├─ n_classes=1: sigmoid → 이진 확률
     └─ n_classes>1: softmax → 클래스별 확률
```

## API 엔드포인트

| Method | Endpoint | 설명 |
|--------|----------|------|
| GET | `/hello` | 서버 상태 확인 |
| GET | `/info` | 시스템 정보 (CPU, 메모리, GPU) |
| POST | `/predict` | 예측 요청 (이미지 업로드 → Redis 큐) |
| GET | `/predict/{task_id}` | 예측 결과 조회 |
| GET | `/download/{task_id}/{outname}` | 결과 파일 다운로드 |
| DELETE | `/predict/{task_id}/delete` | 결과 삭제 |
| DELETE | `/predict/{task_id}/cancel` | 작업 취소 |

## 사용법

### 서버 실행 (Docker)

```bash
docker-compose up -d
```

### 학습

```bash
# 이진 분류 (도복 감지)
python train.py -dtype lodge -e 1200 -b 16

# 다중 분류 (병해충)
python train.py -dtype blight -e 1200 -b 16
```

### 전이 학습

```bash
# lodge 모델 가중치로 loss 모델 학습
python transfer_learning.py -dtype loss -base lodge

# Encoder 동결 (소량 데이터에 효과적)
python transfer_learning.py -dtype loss -base lodge --freeze
```

### 모델 경량화

```bash
# TorchScript 변환
python optimize.py -dtype lodge -m torchscript

# ONNX 변환
python optimize.py -dtype lodge -m onnx

# 추론 속도 벤치마크
python optimize.py -dtype lodge -m benchmark
```

## TF → PyTorch 주요 변환 포인트

코드 내 상세 주석으로 TF/PyTorch 비교를 기록. 주요 차이점:

- **데이터 형식**: NHWC → NCHW (`np.transpose(0,3,1,2)`)
- **학습 루프**: `model.fit()` → 수동 5단계 (`zero_grad → forward → loss → backward → step`)
- **손실 함수**: `BCEWithLogitsLoss`는 sigmoid을 내장하여 수치 안정성 향상, `CrossEntropyLoss`는 원-핫 인코딩 불필요 (클래스 인덱스 직접 사용)
- **콜백**: `ModelCheckpoint`/`EarlyStopping` → 조건문으로 직접 구현
- **추론 모드**: `model.predict()` → `model.eval()` + `torch.no_grad()`
- **GPU 관리**: `ConfigProto`/`Session` → `model.to(device)`
