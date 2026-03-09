"""이미지 처리 유틸리티 테스트

검증 항목:
- 타일 생성/조립의 정합성
- 바이트 단위 변환
- JSON 결과 생성
- 파일 저장/삭제
"""

import math
import os
import sys
import tempfile

import numpy as np
import orjson
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
import utils


class TestMakeTiles:
    """타일 분할 테스트"""

    def test_exact_division(self):
        """이미지가 타일 크기로 정확히 나눠지는 경우"""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        tiles = list(utils.make_tiles(img, tilesize=256, stride_ratio=1.0))
        assert len(tiles) == 4  # 2x2
        assert all(t.shape == (256, 256, 3) for t in tiles)

    def test_remainder_ignored(self):
        """나머지 영역은 버려짐"""
        img = np.zeros((600, 600, 3), dtype=np.uint8)
        tiles = list(utils.make_tiles(img, tilesize=256, stride_ratio=1.0))
        assert len(tiles) == 4  # 2x2 (나머지 88px은 무시)

    def test_overlap_stride(self):
        """stride_ratio=0.5일 때 타일 겹침"""
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        tiles = list(utils.make_tiles(img, tilesize=256, stride_ratio=0.5))
        # stride=128, (512-256)/128+1 = 3 → 3x3 = 9
        assert len(tiles) == 9

    def test_single_tile(self):
        """이미지 크기 = 타일 크기"""
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        tiles = list(utils.make_tiles(img, tilesize=256, stride_ratio=1.0))
        assert len(tiles) == 1

    def test_smaller_than_tile(self):
        """이미지가 타일보다 작으면 타일 0개"""
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        tiles = list(utils.make_tiles(img, tilesize=256, stride_ratio=1.0))
        assert len(tiles) == 0


class TestAssembleTiles:
    """타일 재조립 테스트"""

    def test_roundtrip(self):
        """분할 → 조립 후 원본 복원 확인"""
        img = np.random.rand(512, 512, 1).astype(np.float32)
        tiles = np.array(list(utils.make_tiles(img, tilesize=256, stride_ratio=1.0)))
        assembled = utils.assemble_tiles(tiles, n_row=2, n_col=2, tilesize=256)
        # squeeze 후 2D
        np.testing.assert_array_almost_equal(assembled, img.squeeze())

    def test_output_shape(self, sample_tiles):
        """출력 shape 확인"""
        assembled = utils.assemble_tiles(sample_tiles, n_row=2, n_col=2, tilesize=256)
        assert assembled.shape == (512, 512)  # squeeze된 결과


class TestGetSize:
    """바이트 단위 변환 테스트"""

    def test_bytes(self):
        assert utils.get_size(512) == "512.00B"

    def test_kilobytes(self):
        assert utils.get_size(1024) == "1.00KB"

    def test_megabytes(self):
        assert utils.get_size(1024 * 1024) == "1.00MB"

    def test_gigabytes(self):
        assert utils.get_size(1024 ** 3) == "1.00GB"


class TestMakeJson:
    """JSON 결과 생성 테스트"""

    def test_singleclass_json(self, tmp_path):
        """단일분류 JSON 생성 및 필드 검증"""
        prob = np.random.rand(256, 256).astype(np.float32)
        alpha = np.ones((256, 256), dtype=np.uint8) * 255
        output_path = str(tmp_path) + "/"

        utils.make_json(prob, alpha, 123, output_path, 0.5, 1.1, "lodge")

        result = orjson.loads(open(output_path + "prob.json", "rb").read())
        assert "storage_id" in result
        assert "lodge" in result
        assert "resultAnalisys" in result["lodge"]
        assert "fmean" in result["lodge"]["resultAnalisys"]
        assert "stddev" in result["lodge"]["resultAnalisys"]
        assert "pxlrate" in result["lodge"]["resultAnalisys"]

    def test_loss_json_has_count_loss(self, tmp_path):
        """loss 타입은 count_loss 필드가 추가됨"""
        prob = np.random.rand(256, 256).astype(np.float32)
        alpha = np.ones((256, 256), dtype=np.uint8) * 255
        output_path = str(tmp_path) + "/"

        utils.make_json(prob, alpha, 123, output_path, 0.5, 1.1, "loss")

        result = orjson.loads(open(output_path + "prob.json", "rb").read())
        assert "count_loss" in result["loss"]["resultAnalisys"]

    def test_multiclass_json(self, tmp_path):
        """다중분류 JSON 생성 및 클래스별 결과 검증"""
        prob_per = [np.random.rand(256, 256).astype(np.float32) for _ in range(5)]
        output_path = str(tmp_path) + "/"

        utils.make_json_multi(prob_per, output_path, 0.2, "blight")

        result = orjson.loads(open(output_path + "prob.json", "rb").read())
        expected_classes = ["mark", "ill", "moth", "stinkbug", "caterpillar"]
        for cls in expected_classes:
            assert cls in result
            assert "width" in result[cls]
            assert "height" in result[cls]
            assert "resultAnalisys" in result[cls]


class TestSaveUpload:
    """파일 업로드 저장 테스트"""

    def test_save_and_exists(self, tmp_path, monkeypatch):
        """파일이 올바른 경로에 저장되는지 확인"""
        monkeypatch.chdir(tmp_path)
        content = b"fake image content"
        filepath = utils.save_upload(content, "test-uuid-123")
        assert os.path.exists(filepath)
        assert filepath == "tmp/test-uuid-123.tif"
        with open(filepath, "rb") as f:
            assert f.read() == content


class TestDeleteOldFiles:
    """오래된 파일 삭제 테스트"""

    def test_delete_old(self, tmp_path):
        """경과일 이상된 파일 삭제 확인"""
        # 10일 전 파일 생성
        old_file = tmp_path / "old.txt"
        old_file.write_text("old")
        old_time = os.stat(old_file).st_mtime - (10 * 86400)
        os.utime(old_file, (old_time, old_time))

        utils.delete_old_files(str(tmp_path), 7)
        assert not old_file.exists()

    def test_keep_recent(self, tmp_path):
        """최근 파일은 삭제하지 않음"""
        recent = tmp_path / "recent.txt"
        recent.write_text("new")

        utils.delete_old_files(str(tmp_path), 7)
        assert recent.exists()

    def test_skip_blight_dir(self, tmp_path):
        """blight 디렉토리는 삭제하지 않음"""
        blight_dir = tmp_path / "blight"
        blight_dir.mkdir()

        utils.delete_old_files(str(tmp_path), 0)
        assert blight_dir.exists()
