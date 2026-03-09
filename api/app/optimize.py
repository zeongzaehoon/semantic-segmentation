"""모델 경량화 / 최적화

[TF 원본: lightening/trans.py, lightening/infer.py]
- TF: H5 → TFLite (FP16 양자화) 또는 TensorRT (PB 형식)
- PyTorch: PT → TorchScript 또는 ONNX

[TF vs PyTorch 비교 - 모델 경량화 옵션]

    TF 경량화 방식:
    ┌────────────┐    ┌──────────┐    ┌────────────────┐
    │  .h5 모델  │───▶│  TFLite  │───▶│ 모바일/엣지 배포 │
    │            │    │ (FP16)   │    │                │
    └────────────┘    └──────────┘    └────────────────┘
          │
          └──────────▶┌──────────┐───▶┌────────────────┐
                      │ TensorRT │    │  GPU 서버 배포   │
                      │ (PB)     │    │                │
                      └──────────┘    └────────────────┘

    PyTorch 경량화 방식:
    ┌────────────┐    ┌─────────────┐    ┌────────────────┐
    │  .pt 모델  │───▶│ TorchScript │───▶│  C++/서버 배포   │
    │            │    │ (.pt)       │    │  Python 없이    │
    └────────────┘    └─────────────┘    └────────────────┘
          │
          └──────────▶┌─────────────┐───▶┌────────────────┐
                      │    ONNX     │    │ TensorRT 변환   │
                      │ (.onnx)     │    │ 다양한 런타임    │
                      └─────────────┘    └────────────────┘

사용법:
    # TorchScript 변환
    python optimize.py -dtype lodge -m torchscript

    # ONNX 변환
    python optimize.py -dtype lodge -m onnx

    # 추론 속도 벤치마크
    python optimize.py -dtype blight -m benchmark
"""

import argparse
import time

import torch

from model import UNet


def to_torchscript(model_path: str, output_path: str, n_classes: int, tilesize: int = 256):
    """PyTorch 모델 → TorchScript 변환

    [TF 원본: to_tflite() - TFLite 변환]
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        tflite_model = converter.convert()

    [PyTorch - TorchScript란?]
    - Python 인터프리터 없이 실행 가능한 형식으로 모델을 직렬화
    - C++에서 직접 로드하여 추론 가능 (libtorch)
    - 프로덕션 배포에 적합 (Python 의존성 제거)

    [torch.jit.trace vs torch.jit.script]
    - trace: 샘플 입력을 통과시켜 실행 경로를 기록 (동적 분기 X)
    - script: Python 코드를 TorchScript IR로 컴파일 (동적 분기 O)
    - U-Net은 고정 구조이므로 trace가 적합
    """
    model = UNet(n_classes=n_classes)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # torch.jit.trace: 샘플 입력을 모델에 통과시키면서 연산 그래프를 기록
    # TF의 model.save(format='pb')와 유사하게, 연산 그래프를 고정
    dummy_input = torch.randn(1, 3, tilesize, tilesize)
    traced = torch.jit.trace(model, dummy_input)

    # torch.jit.save: TorchScript 모델을 파일로 저장
    # TF의 converter.convert()와 유사
    torch.jit.save(traced, output_path)
    print(f"[optimize.py] TorchScript saved: {output_path}")


def to_onnx(model_path: str, output_path: str, n_classes: int, tilesize: int = 256):
    """PyTorch 모델 → ONNX 변환

    [TF 원본: to_trt() - TensorRT 변환]
        converter = trt.Converter(input_saved_model_dir=saved_model_dir)
        trt_func = converter.convert()
        converter.build(input_fn=input_fn)
        converter.save(output_saved_model_dir=saved_model_dir)

    [ONNX란?]
    - Open Neural Network Exchange: 프레임워크 간 모델 교환 형식
    - TensorRT, OpenVINO, CoreML 등 다양한 런타임에서 사용 가능
    - TF의 TensorRT 변환보다 범용적 (TensorRT는 NVIDIA GPU 전용)

    [ONNX → TensorRT 변환도 가능]
        trtexec --onnx=model.onnx --saveEngine=model.trt --fp16
    """
    model = UNet(n_classes=n_classes)
    state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(1, 3, tilesize, tilesize)

    # torch.onnx.export: PyTorch 모델을 ONNX 형식으로 내보내기
    #
    # - dynamic_axes: 배치 크기를 가변으로 설정
    #   TF TensorRT의 use_dynamic_shape=True와 동일한 역할
    #   {"input": {0: "batch"}} → 0번째 축(배치)을 동적 크기로 설정
    #
    # - opset_version: ONNX 연산자 집합 버전
    #   높을수록 더 많은 연산 지원 (11 이상 권장)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch"},
            "output": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"[optimize.py] ONNX saved: {output_path}")


def benchmark(model_path: str, n_classes: int, tilesize: int = 256, n_tiles: int = 28):
    """추론 속도 벤치마크

    [TF 원본: lightening/infer.py]
    - TF: TensorRT vs 일반 TF 추론 시간 비교
    - PyTorch: 일반 vs TorchScript 추론 시간 비교

    [torch.cuda.synchronize()가 필요한 이유]
    - GPU 연산은 비동기적으로 실행됨
    - time.time()은 CPU 시간만 측정하므로, GPU 작업 완료를 기다려야 정확한 시간 측정
    - TF에서는 model.predict()가 동기적이라 이 문제가 없음
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[benchmark] device: {device}, n_tiles: {n_tiles}")

    # 일반 PyTorch 모델
    model = UNet(n_classes=n_classes)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval().to(device)

    dummy = torch.randn(n_tiles, 3, tilesize, tilesize).to(device)

    # 워밍업 (GPU 초기화 시간 제외)
    with torch.no_grad():
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # PyTorch 추론
    start = time.time()
    with torch.no_grad():
        result_pt = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    pt_time = time.time() - start
    print(f"[benchmark] PyTorch: {pt_time:.4f}s, output shape: {result_pt.shape}")

    # TorchScript 추론
    ts_path = model_path.replace(".pt", "_traced.pt")
    if not _file_exists(ts_path):
        traced = torch.jit.trace(model, dummy[:1])
        torch.jit.save(traced, ts_path)

    ts_model = torch.jit.load(ts_path, map_location=device)

    # 워밍업
    with torch.no_grad():
        _ = ts_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        result_ts = ts_model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ts_time = time.time() - start
    print(f"[benchmark] TorchScript: {ts_time:.4f}s, output shape: {result_ts.shape}")

    speedup = pt_time / ts_time if ts_time > 0 else 0
    print(f"[benchmark] speedup: {speedup:.2f}x")


def _file_exists(path: str) -> bool:
    import os
    return os.path.isfile(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-dtype", "--detectType", default="lodge")
    parser.add_argument("-m", "--mode", default="torchscript", choices=["torchscript", "onnx", "benchmark"])
    parser.add_argument("-t", "--tilesize", default=256, type=int)
    args = parser.parse_args()

    detect_type = args.detectType
    n_classes = 6 if detect_type == "blight" else 1
    model_path = f"models/model-256-256-0.4_{detect_type}.pt"

    if args.mode == "torchscript":
        output = model_path.replace(".pt", "_traced.pt")
        to_torchscript(model_path, output, n_classes, args.tilesize)
    elif args.mode == "onnx":
        output = model_path.replace(".pt", ".onnx")
        to_onnx(model_path, output, n_classes, args.tilesize)
    elif args.mode == "benchmark":
        benchmark(model_path, n_classes, args.tilesize)
