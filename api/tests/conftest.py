"""테스트 공통 fixture"""

import sys
import os
from unittest.mock import MagicMock

import pytest
import numpy as np

# app 모듈 import를 위한 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))


@pytest.fixture
def sample_image_bgr():
    """테스트용 BGR 이미지 (512x512)"""
    return np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_small():
    """타일 크기보다 작은 이미지 (128x128)"""
    return np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)


@pytest.fixture
def sample_tiles():
    """테스트용 타일 배열 (4개, 256x256, 1채널)"""
    return np.random.rand(4, 256, 256, 1).astype(np.float32)


@pytest.fixture
def mock_redis(monkeypatch):
    """Redis를 mock으로 대체"""
    mock_db0 = MagicMock()
    mock_db1 = MagicMock()
    return mock_db0, mock_db1
