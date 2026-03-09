"""전이 학습 (Transfer Learning) - 기학습 모델로 추가 학습

[TF 원본: translate-learning/tl_singleclass.py, tl_multiclass.py]
- TF: load_model()로 전체 모델 로드 → Model(input, output)으로 재구성 → compile → fit
- PyTorch: load_state_dict()로 가중치 로드 → 그대로 optimizer에 등록 → 학습 루프

[TF vs PyTorch 비교 - 전이 학습 방식]
TF:
    base_model = load_model("model.h5")
    model = Model(inputs=base_model.input, outputs=base_model.output)
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(...)

PyTorch:
    model = UNet(n_classes=1)
    model.load_state_dict(torch.load("model.pt"))
    # 선택적으로 일부 레이어 동결 가능
    optimizer = Adam(model.parameters())  # 또는 filter(requires_grad)
    # 학습 루프 실행

[PyTorch 전이학습의 장점]
- 레이어별로 requires_grad를 설정해서 세밀한 동결/해제 가능
- TF에서는 layer.trainable = False로 설정하는 것과 유사하지만 더 직관적

사용법:
    # 이진 분류 - lodge 기학습 모델로 loss 추가 학습
    python transfer_learning.py -dtype loss -base lodge

    # 다중 분류 - blight 기학습 모델로 추가 학습
    python transfer_learning.py -dtype blight -base blight
"""

import argparse
import logging
import os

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
from train import compute_mean_iou, plot_history

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    if os.environ.get("Process") == "CPU":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def transfer_learn(
    detect_type: str,
    base_type: str,
    tilesize: int = 256,
    stride: float = 0.4,
    maxchannel: int = 256,
    epochs: int = 2000,
    batch_size: int = 16,
    freeze_encoder: bool = False,
):
    """전이 학습 실행

    Args:
        detect_type: 학습 대상 타입
        base_type: 기학습 모델 타입 (가중치를 로드할 모델)
        freeze_encoder: True면 encoder 가중치를 동결 (decoder만 학습)
    """
    device = get_device()
    print(f"[transfer_learning.py] device: {device}")

    # ── 1. 데이터 준비 ──────────────────────────────────────
    filenames, masknames = filenames_train(detect_type)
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

    train_loader = DataLoader(
        SegmentationDataset(t_train, m_train, augment=True),
        batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        SegmentationDataset(t_val, m_val, augment=False),
        batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True,
    )

    # ── 2. 기학습 모델 로드 ─────────────────────────────────
    # [TF 원본]
    #   base_model = load_model(f"models/model-256-256-0.4_{dtype}.h5")
    #   model = Model(inputs=base_model.input, outputs=base_model.output)
    #   model.compile(optimizer="adam", loss="binary_crossentropy")
    #
    # [PyTorch]
    #   1. 동일한 구조의 모델 생성
    #   2. 기학습 가중치 로드
    #   3. (선택) 일부 레이어 동결
    model = UNet(n_classes=n_classes, maxchannel=maxchannel).to(device)

    base_model_path = f"models/model-{tilesize}-{tilesize}-{stride}_{base_type}.pt"
    if os.path.exists(base_model_path):
        # [PyTorch - strict=False]
        # 기본 모델과 현재 모델의 구조가 약간 다를 수 있음 (예: 출력 채널 수)
        # strict=False: 일치하는 레이어만 로드, 불일치하는 레이어는 무시
        state_dict = torch.load(base_model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=False)
        print(f"[transfer_learning.py] loaded base model: {base_model_path}")
    else:
        print(f"[transfer_learning.py] base model not found: {base_model_path}, training from scratch")

    # [PyTorch - Encoder 동결 (선택적)]
    # TF에서는 layer.trainable = False로 설정
    # PyTorch에서는 param.requires_grad = False로 설정
    #
    # requires_grad=False인 파라미터:
    # - backward() 시 그래디언트가 계산되지 않음
    # - optimizer.step()에서 업데이트되지 않음
    # → 기학습된 특징 추출기(encoder)를 보존하면서 분류기(decoder)만 미세 조정
    if freeze_encoder:
        for name, param in model.named_parameters():
            if "enc" in name or "bottleneck" in name:
                param.requires_grad = False
        print("[transfer_learning.py] encoder layers frozen")
        # filter: requires_grad=True인 파라미터만 옵티마이저에 등록
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()))
    else:
        optimizer = torch.optim.Adam(model.parameters())

    criterion = nn.CrossEntropyLoss() if is_multiclass else nn.BCEWithLogitsLoss()

    # ── 3. 학습 루프 (train.py와 동일 구조) ─────────────────
    save_path = f"models/translearn-model-{tilesize}-{maxchannel}-{stride}_{detect_type}.pt"
    best_val_loss = float("inf")
    patience_counter = 0
    patience = 400
    history = {"loss": [], "val_loss": [], "iou": []}

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for tiles, masks in train_loader:
            tiles, masks = tiles.to(device), masks.to(device)
            optimizer.zero_grad()
            output = model(tiles)

            if is_multiclass:
                loss = criterion(output, masks)
            else:
                loss = criterion(output, masks.unsqueeze(1).float())

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0.0
        iou_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for tiles, masks in val_loader:
                tiles, masks = tiles.to(device), masks.to(device)
                output = model(tiles)

                if is_multiclass:
                    loss = criterion(output, masks)
                    preds = output.argmax(dim=1)
                else:
                    loss = criterion(output, masks.unsqueeze(1).float())
                    preds = (output.squeeze(1) > 0.5).long()

                val_loss += loss.item()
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  → saved best model (val_loss: {val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"[transfer_learning.py] Early stopping at epoch {epoch}")
            break

    plot_history(history, tilesize, maxchannel, stride)
    print(f"[transfer_learning.py] Done. Model saved to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--tilesize", default=256, type=int)
    parser.add_argument("-s", "--stride", default=0.4, type=float)
    parser.add_argument("-m", "--maxchannel", default=256, type=int)
    parser.add_argument("-e", "--epoch", default=2000, type=int)
    parser.add_argument("-b", "--batch", default=16, type=int)
    parser.add_argument("-dtype", "--detectType", default="lodge")
    parser.add_argument("-base", "--baseType", default="lodge")
    parser.add_argument("--freeze", action="store_true", help="Freeze encoder layers")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    transfer_learn(
        detect_type=args.detectType,
        base_type=args.baseType,
        tilesize=args.tilesize,
        stride=args.stride,
        maxchannel=args.maxchannel,
        epochs=args.epoch,
        batch_size=args.batch,
        freeze_encoder=args.freeze,
    )
