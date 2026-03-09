"""학습 데이터 유틸리티

[TF 원본: singleclass/utils.py, multiclass/utils.py의 학습 관련 함수들]
- filenames_train, find_valid_sample, train_validation_split, make_generator
→ PyTorch의 Dataset + DataLoader + transforms로 대체

[TF vs PyTorch 비교 - 데이터 파이프라인]
- TF: ImageDataGenerator로 증강 → flow()로 배치 생성 → model.fit()에 전달
- PyTorch: Dataset 클래스 정의 → DataLoader로 배치/셔플 → 학습 루프에서 직접 사용
"""

import glob
import os
from itertools import product

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


# ── 파일 목록 (원본 로직 유지) ──────────────────────────────────

def filenames_train(detect_type: str = "lodge"):
    """학습용 이미지/마스크 파일 경로 반환"""
    if detect_type in ("loss", "lodge"):
        train_files = sorted(glob.glob(f"data/train_{detect_type}/*"))
    else:
        train_files = sorted(glob.glob("data/train/*"))

    filenames = sorted([f for f in train_files if "gt" not in f.lower()])
    masknames = sorted([f for f in train_files if "gt" in f.lower()])
    return filenames, masknames


# ── 타일링 (원본 그대로) ────────────────────────────────────────

def make_tiles(img: np.ndarray, tilesize: int, stride_ratio: float = 0.5):
    """이미지를 타일로 분할"""
    stride = int(tilesize * stride_ratio)
    tiles = []
    for x, y in product(range(0, img.shape[1], stride), range(0, img.shape[0], stride)):
        tile = img[y: y + tilesize, x: x + tilesize]
        if tile.shape[0] == tilesize and tile.shape[1] == tilesize:
            tiles.append(tile)
    return np.array(tiles) if tiles else np.empty((0, tilesize, tilesize, img.shape[2]))


def find_valid_sample(tiles: np.ndarray, masks: np.ndarray):
    """마스크에 최소 1개 이상 픽셀이 있는 타일만 필터링"""
    valid = [i for i, m in enumerate(masks) if m.any()]
    if not valid:
        return np.empty((0, *tiles.shape[1:])), np.empty((0, *masks.shape[1:]))
    return tiles[valid], masks[valid]


# ── PyTorch Dataset ─────────────────────────────────────────────

class SegmentationDataset(Dataset):
    """Semantic Segmentation 학습용 Dataset

    [TF 원본과의 차이]
    - TF: ImageDataGenerator로 증강을 적용하고, flow()로 배치를 만듦
      datagen = ImageDataGenerator(zoom_range=(0.8,1.0), horizontal_flip=True, ...)
      tiles = datagen.flow(tiles, batch_size=batch, seed=32)

    - PyTorch: Dataset 클래스를 정의하고, __getitem__에서 증강 적용
      DataLoader가 배치/셔플/멀티프로세싱을 담당

    [왜 Dataset을 사용하는가?]
    - TF의 ImageDataGenerator는 deprecated (tf.data로 대체 권장)
    - PyTorch의 Dataset/DataLoader 패턴이 더 직관적이고 유연
    - 커스텀 전처리를 __getitem__에서 자유롭게 추가 가능
    """

    def __init__(self, tiles: np.ndarray, masks: np.ndarray, augment: bool = True):
        """
        Args:
            tiles: (N, H, W, C) 이미지 타일 배열 (NHWC, 0~255)
            masks: (N, H, W, 1) 또는 (N, H, W) 마스크 배열
            augment: 데이터 증강 적용 여부
        """
        self.tiles = tiles
        self.masks = masks
        self.augment = augment

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        """
        [TF vs PyTorch - 데이터 증강]
        - TF: ImageDataGenerator가 배치 단위로 증강 (같은 seed로 이미지/마스크 동기화)
        - PyTorch: __getitem__에서 샘플 단위로 증강 적용

        반환값:
        - tile: (C, H, W) float32 텐서 (PyTorch는 NCHW 형식)
        - mask: (H, W) long 텐서 (클래스 인덱스)
        """
        tile = self.tiles[idx]  # (H, W, C)
        mask = self.masks[idx]  # (H, W, 1) 또는 (H, W)

        if self.augment:
            tile, mask = self._augment(tile, mask)

        # (H, W, C) → (C, H, W) : PyTorch 텐서 형식
        # np.transpose: 축 순서를 재배열
        # TF에서는 이 변환이 필요 없음 (TF는 NHWC 사용)
        tile = torch.from_numpy(np.transpose(tile, (2, 0, 1)).astype(np.float32))

        # 마스크 차원 정리: (H, W, 1) → (H, W)
        if mask.ndim == 3:
            mask = mask.squeeze(-1)
        mask = torch.from_numpy(mask.astype(np.int64))

        return tile, mask

    def _augment(self, tile, mask):
        """데이터 증강 - TF 원본의 ImageDataGenerator 설정과 동일

        [TF 원본 증강 설정]
            ImageDataGenerator(
                zoom_range=(0.8, 1.0),
                horizontal_flip=True,
                vertical_flip=True
            )

        [PyTorch 구현]
        - cv2로 직접 구현 (torchvision.transforms보다 마스크 동기화가 쉬움)
        - 이미지와 마스크에 동일한 변환을 적용해야 하므로 seed 대신 같은 파라미터 공유
        """
        # 수평 뒤집기 (50% 확률)
        if np.random.random() > 0.5:
            tile = np.fliplr(tile).copy()
            mask = np.fliplr(mask).copy()

        # 수직 뒤집기 (50% 확률)
        if np.random.random() > 0.5:
            tile = np.flipud(tile).copy()
            mask = np.flipud(mask).copy()

        # 줌 (0.8~1.0배) - center crop 방식으로 구현
        zoom = np.random.uniform(0.8, 1.0)
        if zoom < 1.0:
            h, w = tile.shape[:2]
            new_h, new_w = int(h * zoom), int(w * zoom)
            top = (h - new_h) // 2
            left = (w - new_w) // 2
            tile = cv2.resize(tile[top:top + new_h, left:left + new_w], (w, h))
            mask = cv2.resize(
                mask[top:top + new_h, left:left + new_w], (w, h),
                interpolation=cv2.INTER_NEAREST  # 마스크는 최근접 보간 (클래스 값 보존)
            )

        return tile, mask


# ── 데이터 준비 함수 ────────────────────────────────────────────

def prepare_singleclass_data(filenames, masknames, tilesize, stride):
    """이진 분류 학습 데이터 준비 (lodge, loss)

    [TF 원본: singleclass/train.py - prepare_data()]
    동일 흐름: 이미지 로드 → 타일링 → 유효 샘플 필터 → 학습/검증 분리
    """
    all_tiles = np.empty((0, tilesize, tilesize, 3))
    all_masks = np.empty((0, tilesize, tilesize, 1))

    for fidx, fname in enumerate(filenames):
        img = cv2.imread(fname, cv2.IMREAD_UNCHANGED)[:, :, :3]
        tiles = make_tiles(img, tilesize, stride)

        mask = cv2.imread(masknames[fidx], cv2.IMREAD_GRAYSCALE)
        mask = mask[:, :, np.newaxis] / 255.0  # 0~1 정규화
        masks = make_tiles(mask, tilesize, stride)

        tiles, masks = find_valid_sample(tiles, masks)
        if len(tiles) > 0:
            all_tiles = np.append(all_tiles, tiles, axis=0)
            all_masks = np.append(all_masks, masks, axis=0)

    t_train, t_val, m_train, m_val = train_test_split(
        all_tiles, all_masks, test_size=0.1, shuffle=True
    )
    return t_train, t_val, m_train, m_val


def prepare_multiclass_data(filenames, masknames, tilesize, stride):
    """다중 분류 학습 데이터 준비 (blight)

    [TF 원본: multiclass/train.py - prepare_data()]
    핵심 차이:
    - TF: to_categorical()으로 원-핫 인코딩 → categorical_crossentropy
    - PyTorch: 클래스 인덱스 그대로 사용 → CrossEntropyLoss가 내부에서 처리

    [왜 PyTorch는 원-핫 인코딩이 필요 없는가?]
    - TF의 categorical_crossentropy: (N, H, W, C) 원-핫 마스크 기대
    - PyTorch의 CrossEntropyLoss: (N, H, W) 정수 클래스 인덱스 기대
    - CrossEntropyLoss가 내부적으로 원-핫 변환 + softmax + NLLLoss를 한번에 처리
    """
    all_tiles = np.empty((0, tilesize, tilesize, 3))
    all_masks = np.empty((0, tilesize, tilesize, 1))

    # 클래스 값 파악 (TF 원본 동일)
    masks_raw = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in masknames]
    classes = np.unique(np.concatenate([m.flatten() for m in masks_raw]))
    n_classes = len(classes)

    for fidx, fname in enumerate(filenames):
        img = cv2.imread(fname, cv2.IMREAD_UNCHANGED)[:, :, :3]
        tiles = make_tiles(img, tilesize, stride)

        mask = cv2.imread(masknames[fidx], cv2.IMREAD_GRAYSCALE)
        mask = mask[:, :, np.newaxis]

        # 픽셀 값을 클래스 인덱스로 매핑 (0, 1, 2, ...)
        for i, cls_val in enumerate(classes):
            mask[mask == cls_val] = i

        masks = make_tiles(mask, tilesize, stride)
        tiles, masks = find_valid_sample(tiles, masks)
        if len(tiles) > 0:
            all_tiles = np.append(all_tiles, tiles, axis=0)
            all_masks = np.append(all_masks, masks, axis=0)

    t_train, t_val, m_train, m_val = train_test_split(
        all_tiles, all_masks, test_size=0.1, shuffle=True
    )

    # PyTorch는 원-핫 불필요 (CrossEntropyLoss가 클래스 인덱스를 직접 받음)
    print(f"[data.py] classes: {classes}, n_classes: {n_classes}")
    print(f"[data.py] train tiles: {t_train.shape}, train masks: {m_train.shape}")

    return t_train, t_val, m_train, m_val, n_classes
