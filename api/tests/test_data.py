"""데이터 유틸리티 테스트

검증 항목:
- SegmentationDataset의 출력 shape/타입
- 증강 적용 시 shape 유지
- 타일링/유효 샘플 필터
"""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from data import SegmentationDataset, make_tiles, find_valid_sample


class TestSegmentationDataset:
    """PyTorch Dataset 테스트"""

    @pytest.fixture
    def dataset(self):
        tiles = np.random.randint(0, 255, (10, 256, 256, 3), dtype=np.uint8)
        masks = np.random.randint(0, 2, (10, 256, 256, 1), dtype=np.uint8)
        return SegmentationDataset(tiles, masks, augment=False)

    @pytest.fixture
    def dataset_augmented(self):
        tiles = np.random.randint(0, 255, (10, 256, 256, 3), dtype=np.uint8)
        masks = np.random.randint(0, 2, (10, 256, 256, 1), dtype=np.uint8)
        return SegmentationDataset(tiles, masks, augment=True)

    def test_length(self, dataset):
        assert len(dataset) == 10

    def test_output_types(self, dataset):
        tile, mask = dataset[0]
        assert isinstance(tile, torch.Tensor)
        assert isinstance(mask, torch.Tensor)

    def test_tile_shape_nchw(self, dataset):
        """PyTorch 형식: (C, H, W)"""
        tile, _ = dataset[0]
        assert tile.shape == (3, 256, 256)

    def test_mask_shape(self, dataset):
        """마스크: (H, W) - squeeze된 상태"""
        _, mask = dataset[0]
        assert mask.shape == (256, 256)

    def test_mask_dtype(self, dataset):
        """마스크: int64 (CrossEntropyLoss 요구사항)"""
        _, mask = dataset[0]
        assert mask.dtype == torch.int64

    def test_augment_preserves_shape(self, dataset_augmented):
        """증강 후에도 shape 유지"""
        tile, mask = dataset_augmented[0]
        assert tile.shape == (3, 256, 256)
        assert mask.shape == (256, 256)

    def test_multiclass_mask(self):
        """다중 클래스 마스크 (0~5)"""
        tiles = np.random.randint(0, 255, (5, 256, 256, 3), dtype=np.uint8)
        masks = np.random.randint(0, 6, (5, 256, 256, 1), dtype=np.uint8)
        ds = SegmentationDataset(tiles, masks, augment=False)
        _, mask = ds[0]
        assert mask.min() >= 0
        assert mask.max() <= 5


class TestMakeTilesForTraining:
    """학습용 타일 생성 테스트 (data.py의 make_tiles는 list 반환)"""

    def test_returns_ndarray(self):
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        tiles = make_tiles(img, tilesize=256, stride_ratio=1.0)
        assert isinstance(tiles, np.ndarray)
        assert tiles.shape == (4, 256, 256, 3)

    def test_overlap(self):
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        tiles = make_tiles(img, tilesize=256, stride_ratio=0.5)
        assert len(tiles) == 9


class TestFindValidSample:
    """유효 샘플 필터 테스트"""

    def test_filter_empty_masks(self):
        tiles = np.random.rand(5, 256, 256, 3)
        masks = np.zeros((5, 256, 256, 1))
        masks[0, 100, 100, 0] = 1  # 첫 번째만 유효
        masks[2, 50, 50, 0] = 1    # 세 번째만 유효

        valid_tiles, valid_masks = find_valid_sample(tiles, masks)
        assert len(valid_tiles) == 2

    def test_all_empty(self):
        tiles = np.random.rand(3, 256, 256, 3)
        masks = np.zeros((3, 256, 256, 1))
        valid_tiles, valid_masks = find_valid_sample(tiles, masks)
        assert len(valid_tiles) == 0
