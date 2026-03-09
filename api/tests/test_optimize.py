"""모델 경량화 테스트

검증 항목:
- TorchScript 변환 후 동일 출력
- ONNX export 성공
"""

import os
import sys
import tempfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
from model import UNet


class TestTorchScript:
    """TorchScript 변환 테스트"""

    def test_trace_singleclass(self):
        """이진 분류 모델 trace 성공"""
        model = UNet(n_classes=1, maxchannel=64)
        model.eval()
        dummy = torch.randn(1, 3, 256, 256)
        traced = torch.jit.trace(model, dummy)

        with torch.no_grad():
            orig = model(dummy)
            traced_out = traced(dummy)
        torch.testing.assert_close(orig, traced_out)

    def test_trace_multiclass(self):
        """다중 분류 모델 trace 성공"""
        model = UNet(n_classes=6, maxchannel=64)
        model.eval()
        dummy = torch.randn(1, 3, 256, 256)
        traced = torch.jit.trace(model, dummy)

        with torch.no_grad():
            orig = model(dummy)
            traced_out = traced(dummy)
        torch.testing.assert_close(orig, traced_out)

    def test_save_and_load(self):
        """TorchScript 저장/로드 후 동일 출력"""
        model = UNet(n_classes=1, maxchannel=64)
        model.eval()
        dummy = torch.randn(1, 3, 256, 256)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            traced = torch.jit.trace(model, dummy)
            torch.jit.save(traced, f.name)

            loaded = torch.jit.load(f.name)
            with torch.no_grad():
                orig = model(dummy)
                loaded_out = loaded(dummy)
            torch.testing.assert_close(orig, loaded_out)
            os.unlink(f.name)

    def test_batch_flexibility(self):
        """trace된 모델이 다양한 배치 크기에서 동작"""
        model = UNet(n_classes=1, maxchannel=64)
        model.eval()
        traced = torch.jit.trace(model, torch.randn(1, 3, 256, 256))

        for batch in [1, 4, 8]:
            with torch.no_grad():
                out = traced(torch.randn(batch, 3, 256, 256))
            assert out.shape == (batch, 1, 256, 256)


class TestONNX:
    """ONNX export 테스트"""

    def test_export_singleclass(self):
        """이진 분류 ONNX export"""
        model = UNet(n_classes=1, maxchannel=64)
        model.eval()
        dummy = torch.randn(1, 3, 256, 256)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            torch.onnx.export(
                model, dummy, f.name,
                input_names=["input"], output_names=["output"],
                opset_version=17,
            )
            assert os.path.getsize(f.name) > 0
            os.unlink(f.name)

    def test_export_multiclass(self):
        """다중 분류 ONNX export"""
        model = UNet(n_classes=6, maxchannel=64)
        model.eval()
        dummy = torch.randn(1, 3, 256, 256)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            torch.onnx.export(
                model, dummy, f.name,
                input_names=["input"], output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                opset_version=17,
            )
            assert os.path.getsize(f.name) > 0
            os.unlink(f.name)
