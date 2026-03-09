"""FastAPI 엔드포인트 테스트

검증 항목:
- 헬스체크/시스템 정보
- 예측 요청/조회/삭제/취소
- 파일 다운로드 (존재/미존재)
- Redis 연동 mock
"""

import io
import os
import sys
from unittest.mock import MagicMock, patch

import orjson
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))


@pytest.fixture
def client():
    """Redis를 mock한 TestClient 생성"""
    mock_db0 = MagicMock()
    mock_db1 = MagicMock()

    with patch("main.db0", mock_db0), patch("main.db1", mock_db1):
        from main import app
        yield TestClient(app), mock_db0, mock_db1


class TestHealthCheck:
    def test_hello(self, client):
        tc, _, _ = client
        response = tc.get("/hello")
        assert response.status_code == 200

    def test_info(self, client):
        tc, _, _ = client
        response = tc.get("/info")
        assert response.status_code == 200
        data = response.json()
        assert "sys_info" in data
        assert "cpu_info" in data
        assert "mem_info" in data


class TestPredict:
    def test_predict_submit(self, client, tmp_path):
        """예측 요청 제출"""
        tc, mock_db0, mock_db1 = client

        # 가짜 이미지 파일 (512x512 PNG)
        import numpy as np
        from PIL import Image as PILImage

        img = PILImage.new("RGB", (512, 512), color="red")
        buf = io.BytesIO()
        img.save(buf, format="TIFF")
        buf.seek(0)

        response = tc.post(
            "/predict?tilesize=256&type=lodge&mout=true&pout=true",
            files={"file": ("test.tif", buf, "image/tiff")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "uuid" in data
        assert len(data["uuid"]) == 1

        # Redis에 작업이 등록되었는지 확인
        assert mock_db0.zadd.called
        assert mock_db1.set.called

    def test_predict_read_queued(self, client):
        """대기 중인 작업 조회"""
        tc, _, mock_db1 = client
        task_data = {
            "uuid": "test-id",
            "result": {"status": 10, "width": 512, "height": 512},
        }
        mock_db1.get.return_value = orjson.dumps(task_data)

        response = tc.get("/predict/test-id")
        assert response.status_code == 200
        assert response.json()["result"]["status"] == 10

    def test_predict_read_completed(self, client):
        """완료된 작업 조회 - 다운로드 경로 포함"""
        tc, _, mock_db1 = client
        task_data = {
            "uuid": "test-id",
            "result": {"status": 40, "width": 512, "height": 512},
        }
        mock_db1.get.return_value = orjson.dumps(task_data)

        response = tc.get("/predict/test-id")
        assert response.status_code == 200
        data = response.json()
        assert data["result"]["mout"] == "/download/test-id/mout"
        assert data["result"]["pout"] == "/download/test-id/pout"

    def test_predict_read_not_found(self, client):
        """존재하지 않는 작업 조회"""
        tc, _, mock_db1 = client
        mock_db1.get.return_value = None

        response = tc.get("/predict/nonexistent")
        assert response.status_code == 404


class TestDownload:
    def test_download_not_found(self, client):
        """파일 없을 때 404"""
        tc, _, _ = client
        response = tc.get("/download/fake-id/mout")
        assert response.status_code == 404

    def test_download_exists(self, client, tmp_path, monkeypatch):
        """파일 존재 시 다운로드"""
        tc, _, _ = client
        # static/task-id/mout.tif 파일 생성
        task_dir = tmp_path / "static" / "test-id"
        task_dir.mkdir(parents=True)
        (task_dir / "mout.tif").write_bytes(b"fake tif")

        monkeypatch.chdir(tmp_path)
        response = tc.get("/download/test-id/mout")
        assert response.status_code == 200

    def test_download_storage_not_found(self, client):
        """병해충 다운로드 - 파일 없을 때 404"""
        tc, _, _ = client
        response = tc.get("/download_storage/123456/mout")
        assert response.status_code == 404


class TestDelete:
    def test_delete_not_found(self, client):
        """존재하지 않는 작업 삭제"""
        tc, _, _ = client
        response = tc.request("DELETE", "/predict/nonexistent/delete")
        assert response.status_code == 200
        assert response.json()["returnCode"] == -3

    def test_cancel_task(self, client):
        """작업 취소"""
        tc, mock_db0, mock_db1 = client
        task_data = {
            "uuid": "test-id",
            "timestamp": 12345.0,
            "result": {"status": 10},
        }
        mock_db1.get.return_value = orjson.dumps(task_data)

        response = tc.request("DELETE", "/predict/test-id/cancel")
        assert response.status_code == 200
        assert response.json()["returnCode"] == 200

        # Redis에서 큐 제거 확인
        mock_db0.zremrangebyscore.assert_called_once()
        # 상태 50으로 업데이트 확인
        mock_db1.set.assert_called_once()

    def test_cancel_not_found(self, client):
        """존재하지 않는 작업 취소"""
        tc, _, mock_db1 = client
        mock_db1.get.return_value = None

        response = tc.request("DELETE", "/predict/nonexistent/cancel")
        assert response.status_code == 200
        assert response.json()["returnCode"] == -3
