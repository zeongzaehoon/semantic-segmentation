"""PyTorch 학습 스크립트 - 이진/다중 분류 통합

[TF 원본: singleclass/train.py, multiclass/train.py]
- TF: model.fit()에 generator, callbacks 전달 → 자동 학습
- PyTorch: 학습 루프를 직접 작성 (더 세밀한 제어 가능)

[TF vs PyTorch 비교 - 학습 흐름]
TF:
    model = unet_drop()
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(generator, epochs=300, callbacks=[checkpoint, early_stop])

PyTorch:
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(300):
        for batch in dataloader:
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

사용법:
    # 이진 분류 (lodge)
    python train.py -dtype lodge -e 1200 -b 16

    # 다중 분류 (blight)
    python train.py -dtype blight -e 1200 -b 16
"""

import argparse
import logging
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import (
    SegmentationDataset,
    filenames_train,
    prepare_multiclass_data,
    prepare_singleclass_data,
)
from model import UNet

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if os.environ.get("Process") == "CPU":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(
    detect_type: str,
    tilesize: int = 256,
    stride: float = 0.4,
    maxchannel: int = 256,
    epochs: int = 1200,
    batch_size: int = 16,
):
    device = get_device()
    print(f"[train.py] device: {device}")

    # ── 1. 데이터 준비 ──────────────────────────────────────
    filenames, masknames = filenames_train(detect_type)
    print(f"[train.py] filenames: {filenames}")
    print(f"[train.py] masknames: {masknames}")

    is_multiclass = detect_type == "blight"

    if is_multiclass:
        t_train, t_val, m_train, m_val, n_classes = prepare_multiclass_data(
            filenames, masknames, tilesize, stride
        )
    else:
        t_train, t_val, m_train, m_val = prepare_singleclass_data(
            filenames, masknames, tilesize, stride
        )
        n_classes = 1

    # [PyTorch - DataLoader]
    # TF에서는 ImageDataGenerator.flow()가 배치/증강을 담당
    # PyTorch에서는 DataLoader가 Dataset에서 배치를 꺼내고, 셔플/멀티프로세싱 처리
    #
    # - shuffle=True: 매 에폭마다 데이터 순서를 섞음 (과적합 방지)
    # - num_workers: 데이터 로딩에 사용할 서브프로세스 수
    #   TF의 workers=4, use_multiprocessing=True와 동일한 역할
    # - pin_memory=True: GPU 학습 시 데이터 전송 속도 향상
    #   (CPU→GPU 복사를 비동기로 처리하기 위해 고정 메모리 사용)
    train_dataset = SegmentationDataset(t_train, m_train, augment=True)
    val_dataset = SegmentationDataset(t_val, m_val, augment=False)

    # 배치 > 타일 수 체크 (TF 원본 동일)
    if batch_size > len(train_dataset):
        batch_size = 1
        print("[train.py] Warning: batch > tiles, setting batch=1")

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    # ── 2. 모델/옵티마이저/손실함수 설정 ────────────────────
    model = UNet(n_classes=n_classes, maxchannel=maxchannel).to(device)

    # [TF vs PyTorch - 옵티마이저]
    # TF: model.compile(optimizer="adam")
    # PyTorch: torch.optim.Adam(model.parameters())
    #   - model.parameters(): 모델의 모든 학습 가능한 가중치를 옵티마이저에 등록
    #   - TF에서는 compile() 시 자동으로 연결됨
    optimizer = torch.optim.Adam(model.parameters())

    # [TF vs PyTorch - 손실 함수]
    # 이진 분류:
    #   TF: loss="binary_crossentropy" (sigmoid 출력에 적용)
    #   PyTorch: BCEWithLogitsLoss (sigmoid + BCE를 합친 것, 수치 안정성 향상)
    #
    # 다중 분류:
    #   TF: loss="categorical_crossentropy" (softmax 출력 + 원-핫 마스크)
    #   PyTorch: CrossEntropyLoss (softmax + NLL을 합친 것, 클래스 인덱스 직접 사용)
    if is_multiclass:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    # ── 3. 학습 루프 ────────────────────────────────────────
    # [TF 원본의 callbacks를 수동 구현]
    # - ModelCheckpoint → best_val_loss 추적 후 torch.save()
    # - EarlyStopping → patience 카운터로 구현
    model_path = f"models/model-{tilesize}-{maxchannel}-{stride}_{detect_type}.pt"
    os.makedirs("models", exist_ok=True)

    best_val_loss = float("inf")
    patience_counter = 0
    patience = 400  # TF 원본 동일

    history = {"loss": [], "val_loss": [], "iou": []}

    for epoch in range(epochs):
        # ── 학습 단계 ────────────────────────────────────
        # model.train(): 학습 모드 (Dropout 활성화, BatchNorm 배치 통계 사용)
        # TF에서는 model.fit() 호출 시 자동으로 학습 모드
        model.train()
        train_loss = 0.0

        for tiles, masks in train_loader:
            tiles = tiles.to(device)     # (B, C, H, W)
            masks = masks.to(device)     # (B, H, W)

            # [PyTorch 학습 5단계 - TF의 model.fit()이 내부적으로 하는 것]
            #
            # 1. optimizer.zero_grad(): 이전 배치의 그래디언트 초기화
            #    - TF에서는 자동으로 처리됨
            #    - PyTorch는 그래디언트가 누적되므로 매 배치마다 초기화 필요
            optimizer.zero_grad()

            # 2. Forward pass: 모델에 입력을 넣어 예측값 계산
            output = model(tiles)  # (B, n_classes, H, W)

            # 3. Loss 계산
            if is_multiclass:
                # CrossEntropyLoss: (B, C, H, W) 예측 vs (B, H, W) 타겟
                # 타겟은 클래스 인덱스 (원-핫 아님)
                loss = criterion(output, masks)
            else:
                # BCEWithLogitsLoss: 마스크를 float으로 변환하고 shape 맞추기
                # (B, H, W) → (B, 1, H, W)
                loss = criterion(output, masks.unsqueeze(1).float())

            # 4. loss.backward(): 역전파로 그래디언트 계산
            #    - TF에서는 GradientTape 또는 model.fit() 내부에서 자동 수행
            #    - 계산 그래프를 역방향으로 따라가며 각 파라미터의 기울기(∂L/∂w)를 계산
            loss.backward()

            # 5. optimizer.step(): 그래디언트로 가중치 업데이트 (w = w - lr * ∂L/∂w)
            #    - TF에서는 optimizer.apply_gradients() 또는 model.fit() 내부에서 수행
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── 검증 단계 ────────────────────────────────────
        # model.eval(): 추론 모드 (Dropout 비활성화, BatchNorm 학습된 통계 사용)
        # torch.no_grad(): 그래디언트 계산 비활성화 (메모리 절약)
        model.eval()
        val_loss = 0.0
        iou_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for tiles, masks in val_loader:
                tiles = tiles.to(device)
                masks = masks.to(device)

                output = model(tiles)

                if is_multiclass:
                    loss = criterion(output, masks)
                    # IoU 계산: argmax로 클래스 예측 → 정답과 비교
                    preds = output.argmax(dim=1)
                else:
                    loss = criterion(output, masks.unsqueeze(1).float())
                    preds = (output.squeeze(1) > 0.5).long()

                val_loss += loss.item()

                # Mean IoU 계산 (TF의 MeanIoU / OneHotMeanIoU와 동일한 지표)
                iou_sum += compute_mean_iou(preds, masks, n_classes if is_multiclass else 2)
                val_count += 1

        val_loss /= len(val_loader)
        mean_iou = iou_sum / val_count if val_count > 0 else 0.0

        history["loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["iou"].append(mean_iou)

        if epoch % 10 == 0:
            print(f"[Epoch {epoch}/{epochs}] loss: {train_loss:.4f}, "
                  f"val_loss: {val_loss:.4f}, mean_iou: {mean_iou:.4f}")

        # ── ModelCheckpoint (TF 원본: save_best_only=True) ──
        # [TF]
        #   ModelCheckpoint("model.h5", save_best_only=True)
        #   → val_loss가 개선될 때만 모델 저장
        #
        # [PyTorch]
        #   torch.save(model.state_dict(), path)
        #   - TF의 model.save()와 달리, 가중치(state_dict)만 저장
        #   - 모델 구조는 코드에서 정의하고, 가중치만 로드하는 방식
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_path)
            print(f"  → saved best model (val_loss: {val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # ── EarlyStopping (TF 원본: patience=400) ───────────
        # [TF]
        #   EarlyStopping(monitor="val_loss", patience=400)
        #   → val_loss가 400 에폭 동안 개선되지 않으면 학습 중단
        if patience_counter >= patience:
            print(f"[train.py] Early stopping at epoch {epoch}")
            break

    # ── 학습 히스토리 시각화 (TF 원본: plot_history()) ───────
    plot_history(history, tilesize, maxchannel, stride)
    print(f"[train.py] Training complete. Best model saved to {model_path}")


def compute_mean_iou(preds: torch.Tensor, targets: torch.Tensor, n_classes: int) -> float:
    """Mean IoU 계산

    [TF 원본: MeanIoU(num_classes=2) / OneHotMeanIoU(num_classes=n)]
    - IoU = Intersection / Union (각 클래스별로 계산 후 평균)
    - Intersection: 예측과 정답이 모두 해당 클래스인 픽셀 수
    - Union: 예측 또는 정답이 해당 클래스인 픽셀 수
    """
    ious = []
    for cls in range(n_classes):
        pred_mask = (preds == cls)
        target_mask = (targets == cls)
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item()
        if union > 0:
            ious.append(intersection / union)
    return np.mean(ious) if ious else 0.0


def plot_history(history: dict, tilesize: int, maxchannel: int, stride: float):
    """학습 히스토리 시각화 (TF 원본의 plot_history()와 동일)"""
    os.makedirs("plots", exist_ok=True)

    fig, loss_ax = plt.subplots()
    acc_ax = loss_ax.twinx()

    loss_ax.plot(history["loss"], "y", label="loss")
    loss_ax.plot(history["val_loss"], "r", label="val_loss")
    acc_ax.plot(history["iou"], "b", label="mean_iou")

    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Loss")
    acc_ax.set_ylabel("Mean IoU")

    loss_ax.legend(loc="upper left")
    acc_ax.legend(loc="lower left")
    plt.savefig(f"plots/loss-{tilesize}-{maxchannel}-{stride}.png")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--tilesize", default=256, type=int)
    parser.add_argument("-s", "--stride", default=0.4, type=float)
    parser.add_argument("-m", "--maxchannel", default=256, type=int)
    parser.add_argument("-e", "--epoch", default=1200, type=int)
    parser.add_argument("-b", "--batch", default=16, type=int)
    parser.add_argument("-dtype", "--detectType", default="lodge")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    train(
        detect_type=args.detectType,
        tilesize=args.tilesize,
        stride=args.stride,
        maxchannel=args.maxchannel,
        epochs=args.epoch,
        batch_size=args.batch,
    )
