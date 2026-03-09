# AI Server - 농업 항공영상 Semantic Segmentation

> U-Net 기반 딥러닝 모델로 항공/위성 영상에서 작물 피해(도복, 손실, 병해충)를 자동 감지하는 분석 서버

## 주요 성과

**정확도 향상** - 기존 U-Net 모델에 Mean IoU 평가 지표를 도입하여 클래스 불균형 환경에서도 신뢰성 있는 학습 품질 모니터링 달성

**Multi-Class 분류 확장** - 이진 분류(도복/손실) 전용이었던 모델을 다중 클래스(병해충 6종) 분류까지 지원하도록 확장. 분리되어 있던 singleclass/multiclass 모델 코드를 `n_classes` 파라미터 하나로 통합

**모델 경량화 및 전이 학습** - TorchScript/ONNX 변환으로 Python 없이 C++ 배포 가능. 기학습 모델 가중치를 활용한 Transfer Learning으로 새로운 작물/병해 유형에 빠르게 적용. Encoder 동결 옵션으로 소량 데이터에서도 효과적 학습

**메모리 최적화** - 타일링에 generator 패턴을 적용하여 대용량 항공영상(~10GB) 처리 시 메모리 병목 최소화. `torch.no_grad()`, `ReLU(inplace=True)`, `pin_memory` 등 PyTorch 메모리 최적화 기법 적용

## 시스템 아키텍처

```
                          ┌─────────────────────────────────────────────┐
                          │              Docker Compose                 │
                          │                                             │
  Client ──▶ :3401 ──▶    │    Nginx ──▶ FastAPI (gunicorn + uvicorn)   │
                          │                  │                          │
                          │             Redis Queue                     │
                          │            (Sorted Set)                     │
                          │                  │                          │
                          │           Worker Process                    │
                          │                  │                          │
                          │          PyTorch U-Net Model                │
                          │          (CUDA GPU inference)               │
                          │                  │                          │
                          │              Save Result                    │
                          │             (JSON/TIF/PNG)                  │
                          └─────────────────────────────────────────────┘
```

**처리 흐름**: 클라이언트가 항공영상을 업로드하면 Redis 큐에 등록되고, Worker가 순차적으로 꺼내 U-Net 모델로 추론 후 분석 결과(마스크 이미지, JSON 통계)를 생성합니다.

## 프로젝트 구조

```
ai-server/
├── api/                          # API 서버 (PyTorch + FastAPI)
│   ├── app/
│   │   ├── main.py               #   FastAPI 엔드포인트 (ORJSONResponse)
│   │   ├── worker.py             #   Redis 폴링 기반 예측 워커
│   │   ├── model.py              #   U-Net 모델 (4-stage Encoder/Decoder + Skip Connection)
│   │   ├── data.py               #   학습 데이터 파이프라인 (Dataset + DataLoader)
│   │   ├── train.py              #   학습 루프 (ModelCheckpoint, EarlyStopping)
│   │   ├── transfer_learning.py  #   전이 학습 (Encoder 동결 옵션)
│   │   ├── optimize.py           #   모델 경량화 (TorchScript / ONNX)
│   │   ├── utils.py              #   이미지 처리 (타일링, 결과 생성, GeoTIFF)
│   │   ├── config.py             #   설정값 (dataclass)
│   │   └── schemas.py            #   요청/응답 스키마 (dataclass)
│   ├── tests/                    #   테스트 코드 (pytest)
│   ├── Dockerfile                #   pytorch/pytorch:2.1.0-cuda12.1 기반
│   ├── docker-compose.yml        #   단독 실행용
│   ├── gunicorn.conf.py          #   UvicornWorker 설정
│   ├── entry.sh                  #   worker + gunicorn 동시 실행
│   └── requirements.txt
│
├── nginx/                        # 리버스 프록시
│   ├── Dockerfile
│   └── nginx.conf
│
├── redis/                        # 작업 큐 + 결과 저장
│   └── Dockerfile
│
├── deploy/                       # 배포 스크립트
│   ├── docker-compose.yml        #   프로덕션 배포용
│   ├── train_singleclass.sh      #   단일분류 학습 (lodge, loss)
│   ├── train_multiclass.sh       #   다중분류 학습 (blight)
│   ├── save_images.sh            #   Docker 이미지 저장
│   └── load_images.sh            #   Docker 이미지 로드
│
├── docker-compose.yml            # 개발 환경 (볼륨 마운트)
├── cuda_install.sh               # CUDA 12.1 설치
├── gpu_driver_install.sh         # NVIDIA 드라이버 530+ 설치
└── nvidia_docker_install.sh      # NVIDIA Container Toolkit 설치
```

## 기술 스택

| 구분 | 기술 |
|------|------|
| **DL 프레임워크** | PyTorch 2.1.0 + CUDA 12.1 |
| **모델** | U-Net (Conv + BatchNorm + ReLU, Dropout, Skip Connection) |
| **API** | FastAPI + gunicorn + uvicorn (async ASGI) |
| **JSON 직렬화** | orjson (Rust 기반, stdlib 대비 2~10x 빠름) |
| **작업 큐** | Redis Sorted Set (우선순위 큐) |
| **이미지 처리** | OpenCV, Pillow, rasterio (GeoTIFF) |
| **모델 경량화** | TorchScript, ONNX |
| **컨테이너** | Docker Compose (API + Nginx + Redis) |
| **GPU** | NVIDIA Container Toolkit (`--gpus all`) |

## U-Net 모델 구조

```
Input (3ch, 256x256)
  │
  ├─ Encoder 1: ConvBlock(3→32)   ──────────────────────── Skip ──┐
  ├─ MaxPool + Encoder 2: ConvBlock(32→64)  ─────────── Skip ──┐  │
  ├─ MaxPool + Encoder 3: ConvBlock(64→128) ──────── Skip ──┐  │  │
  ├─ MaxPool + Dropout + Encoder 4: ConvBlock(128→256) ──┐  │  │  │
  │                                                      │  │  │  │
  ├─ MaxPool + Dropout + Bottleneck(256→512) + Dropout   │  │  │  │
  │                                                      │  │  │  │
  ├─ UpConv + Cat ── Decoder 4 + Dropout ────────────────┘  │  │  │
  ├─ UpConv + Cat ── Decoder 3 + Dropout ───────────────────┘  │  │
  ├─ UpConv + Cat ── Decoder 2 ────────────────────────────────┘  │
  ├─ UpConv + Cat ── Decoder 1 ───────────────────────────────────┘
  │
  └─ Conv2d(1x1) → n_classes
     ├─ n_classes=1: sigmoid → 이진 확률 (도복/손실)
     └─ n_classes>1: softmax → 클래스별 확률 (병해충)
```

## 빠른 시작

### 환경 설정 (GPU 서버)

```bash
# 1. NVIDIA 드라이버 설치 (530+)
bash gpu_driver_install.sh

# 2. CUDA 12.1 설치
bash cuda_install.sh

# 3. NVIDIA Container Toolkit 설치
bash nvidia_docker_install.sh
```

### 서버 실행

```bash
# 개발 환경 (볼륨 마운트)
docker-compose up -d

# 프로덕션 배포
cd deploy && docker-compose up -d
```

### 학습

```bash
# 단일분류 (도복/손실 감지)
bash deploy/train_singleclass.sh

# 다중분류 (병해충 6종)
bash deploy/train_multiclass.sh

# 전이 학습 (기존 모델 가중치 활용)
docker run --rm -it --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  sinto-ai-api python transfer_learning.py -dtype loss -base lodge

# 모델 경량화
docker run --rm -it --gpus all \
  -v $(pwd)/models:/app/models \
  sinto-ai-api python optimize.py -dtype lodge -m torchscript
```

## REST API

### 예측 요청

```bash
# 이미지 업로드 → 분석 시작 (비동기, task_id 반환)
curl -X POST -F file=@field.tif \
  "http://localhost:3401/predict?mout=true&pout=true&scale=16&tilesize=256"
```

### 결과 조회

```bash
# 분석 상태 확인
curl "http://localhost:3401/predict/{task_id}"
```

| status | 상태 |
|--------|------|
| 10 | 큐 대기 (queued) |
| 20 | 처리 중 (running) |
| 30 | 실패 (failed) |
| 40 | 완료 (completed) |
| 50 | 취소 (canceled) |

### 결과 다운로드

```bash
# 마스크 오버레이 이미지
curl -O "http://localhost:3401/download/{task_id}/mout"

# 분석 결과 JSON
curl -O "http://localhost:3401/download/{task_id}/pout"
```

### 작업 관리

```bash
# 대기 중인 작업 취소
curl -X DELETE "http://localhost:3401/predict/{task_id}/cancel"

# 완료된 결과 삭제
curl -X DELETE "http://localhost:3401/predict/{task_id}/delete"
```

### 시스템 정보

```bash
curl "http://localhost:3401/info"
```

```json
{
  "sys_info": { "System": "Linux", "Machine": "x86_64" },
  "cpu_info": { "Physical cores": 4, "Logical cores": 8, "CPU usage": 2.3 },
  "mem_info": { "Total": "15.59GB", "Available": "11.78GB", "Percentage": 24.4 }
}
```
