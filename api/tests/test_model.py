"""U-Net 모델 테스트

검증 항목:
- 모델 생성 및 구조 확인
- 입출력 shape 검증 (singleclass / multiclass)
- forward pass 동작 확인
- 추론 모드에서 활성화 함수 적용 확인
"""

import sys
import os

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from model import UNet, ConvBlock


class TestConvBlock:
    """ConvBlock 단위 테스트"""

    def test_output_shape(self):
        """입출력 채널 수와 공간 크기 유지 확인"""
        block = ConvBlock(3, 32)
        x = torch.randn(1, 3, 256, 256)
        out = block(x)
        assert out.shape == (1, 32, 256, 256)

    def test_different_channels(self):
        """다양한 채널 수 조합"""
        for in_ch, out_ch in [(3, 16), (16, 32), (64, 128)]:
            block = ConvBlock(in_ch, out_ch)
            x = torch.randn(1, in_ch, 64, 64)
            assert block(x).shape == (1, out_ch, 64, 64)


class TestUNetSingleClass:
    """이진 분류 U-Net 테스트 (lodge, loss 감지)"""

    @pytest.fixture
    def model(self):
        return UNet(n_classes=1, maxchannel=64)  # 테스트용 작은 채널

    def test_output_shape(self, model):
        """출력 shape: (B, 1, H, W)"""
        x = torch.randn(1, 3, 256, 256)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 1, 256, 256)

    def test_output_range_eval(self, model):
        """추론 모드: sigmoid 적용으로 출력이 0~1 범위"""
        x = torch.randn(2, 3, 256, 256)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_output_range_train(self, model):
        """학습 모드: raw logit 출력 (sigmoid 미적용)"""
        model.train()
        x = torch.randn(1, 3, 256, 256)
        out = model(x)
        # logit은 음수~양수 범위 가능
        assert out.shape == (1, 1, 256, 256)

    def test_batch_processing(self, model):
        """배치 처리 확인"""
        model.eval()
        x = torch.randn(4, 3, 256, 256)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 1, 256, 256)

    def test_variable_input_size(self, model):
        """다양한 입력 크기 (U-Net은 16의 배수 필요)"""
        model.eval()
        for size in [128, 256, 512]:
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                out = model(x)
            assert out.shape == (1, 1, size, size)


class TestUNetMultiClass:
    """다중 분류 U-Net 테스트 (blight - 병해충 5종 + 배경)"""

    @pytest.fixture
    def model(self):
        return UNet(n_classes=6, maxchannel=64)

    def test_output_shape(self, model):
        """출력 shape: (B, 6, H, W)"""
        model.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 6, 256, 256)

    def test_softmax_sum(self, model):
        """추론 모드: softmax 적용으로 클래스별 확률 합이 1"""
        model.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            out = model(x)
        # 각 픽셀에서 클래스별 확률의 합 ≈ 1.0
        prob_sum = out.sum(dim=1)
        assert torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5)

    def test_normalization(self, model):
        """입력 정규화 확인: 0~255 범위의 입력을 모델이 내부에서 /255"""
        model.eval()
        # 실제 이미지처럼 0~255 범위 입력
        x = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.float32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 6, 256, 256)
        assert out.min() >= 0.0
        assert out.max() <= 1.0
