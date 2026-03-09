"""FastAPI 서버 - 기존 Flask API와 동일한 엔드포인트 제공

[Flask vs FastAPI 비교]
- Flask: @app.route("/predict", methods=["POST"])
- FastAPI: @app.post("/predict")
- Flask: request.args.get("tilesize", default=256, type=int)
- FastAPI: Query(default=256) 타입 어노테이션으로 자동 변환
- Flask: flask.jsonify(data) → 수동 JSON 직렬화
- FastAPI: dict/dataclass 반환 시 자동 JSON 직렬화 (orjson 사용)
"""

import logging
import os
import platform
import shutil
import time
import uuid

import orjson
import psutil
import redis
from fastapi import FastAPI, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, ORJSONResponse
from PIL import Image

import utils
from config import PATHS, REDIS
from schemas import TaskData, TileMeta, OutputFlags, TaskResult, TaskOutput

# ── FastAPI 앱 생성 ─────────────────────────────────────────────
# Flask: app = flask.Flask("Rice Rodge Detection")
# FastAPI: default_response_class로 모든 응답에 orjson 적용
app = FastAPI(
    title="Semantic Segmentation API",
    default_response_class=ORJSONResponse,
)

# CORS 설정 (Flask의 CORS(app)과 동일)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# PIL 이미지 최대 크기 제한 해제
Image.MAX_IMAGE_PIXELS = None

logger = logging.getLogger(__name__)

# ── Redis 연결 ──────────────────────────────────────────────────
# 기존과 동일: db0 = 작업 큐, db1 = 결과 저장
db0 = redis.StrictRedis(host=REDIS.host, port=REDIS.port, db=0)
db1 = redis.StrictRedis(host=REDIS.host, port=REDIS.port, db=1)


# ── 헬스체크 ────────────────────────────────────────────────────
@app.get("/hello")
async def hello():
    """서버 상태 확인용"""
    return "Hello"


# ── 시스템 정보 ─────────────────────────────────────────────────
@app.get("/info")
async def get_sys_info():
    """시스템/CPU/메모리 정보 반환"""
    u_name = platform.uname()
    cpu_freq = psutil.cpu_freq()
    v_mem = psutil.virtual_memory()
    return {
        "sys_info": {
            "System": u_name.system,
            "Release": u_name.release,
            "Version": u_name.version,
            "Machine": u_name.machine,
        },
        "cpu_info": {
            "Physical cores": psutil.cpu_count(logical=False),
            "Logical cores": psutil.cpu_count(logical=True),
            "Max Freq": f"{cpu_freq.max:.2f}MHz",
            "Min Freq": f"{cpu_freq.min:.2f}MHz",
            "Current Freq": f"{cpu_freq.current:.2f}MHz",
            "CPU usage": psutil.cpu_percent(),
        },
        "mem_info": {
            "Total": utils.get_size(v_mem.total),
            "Available": utils.get_size(v_mem.available),
            "Used": utils.get_size(v_mem.used),
            "Percentage": v_mem.percent,
        },
    }


# ── 예측 요청 ───────────────────────────────────────────────────
@app.post("/predict")
async def predict(
    file: list[UploadFile] = File(...),
    tilesize: int = Query(default=256),
    scale: int = Query(default=16),
    mout: bool = Query(default=False),
    pout: bool = Query(default=False),
    type: str = Query(default="lodge"),
    crop: str = Query(default="rice"),
    upload_id: int = Query(default=-1),
    storage_id: int = Query(default=0),
    gsd: float = Query(default=1.1),
):
    """이미지 파일을 받아 예측 작업을 Redis 큐에 등록

    [Flask 원본과의 차이]
    - Flask: request.files.getlist('file') + request.args.get(...)
    - FastAPI: 함수 파라미터로 파일과 쿼리를 선언적으로 받음
    - FastAPI의 UploadFile은 비동기 read()를 지원
    """
    task_list = []

    for img_file in file:
        time_stamp = time.time()
        output_path = ""

        try:
            task_id = str(uuid.uuid4())
            content = await img_file.read()  # FastAPI: 비동기 파일 읽기
            filepath = utils.save_upload(content, task_id)

            img_shape = Image.open(filepath).size
            n_row = img_shape[1] // tilesize
            n_col = img_shape[0] // tilesize

            # dataclass로 작업 데이터 구성
            data_tx = TaskData(
                uuid=task_id,
                storage_id=storage_id,
                filepath=filepath,
                meta=TileMeta(
                    tilesize=tilesize,
                    scale=scale,
                    rows=n_row,
                    cols=n_col,
                ),
                flags=OutputFlags(mout=mout, pout=pout),
                type=type,
                crop=crop,
                gsd=gsd,
            )

            output_tx = TaskOutput(
                uuid=task_id,
                storage_id=storage_id,
                timestamp=time_stamp,
                result=TaskResult(
                    width=tilesize * n_col,
                    height=tilesize * n_row,
                    number_of_tiles=n_row * n_col,
                ),
                type=type,
                crop=crop,
                source_filename=img_file.filename,
                upload_id=upload_id,
                gsd=gsd,
            )

            # Redis에 작업 등록 (dataclass → dict → orjson 직렬화)
            db0.zadd("data_queue", {data_tx.serialize(): time_stamp})
            db1.set(task_id, output_tx.serialize())

            # 출력 디렉토리 생성
            if type == "blight":
                dtype_path = f"{type}/{storage_id // 100000}/{storage_id // 1000}/{storage_id}"
            else:
                dtype_path = task_id
            output_path = PATHS.output + dtype_path
            os.makedirs(output_path, exist_ok=True)

            task_list.append(task_id)

        except Exception as err:
            logger.exception("predict error")
            if output_path and os.path.isdir(output_path):
                shutil.rmtree(output_path)
            return ORJSONResponse(
                {"returnCode": -1, "reason": str(err)},
                status_code=500,
            )

    return {"uuid": task_list}


# ── 예측 결과 조회 ──────────────────────────────────────────────
@app.get("/predict/{task_id}")
async def predict_read(task_id: str):
    """작업 상태/결과 조회"""
    data_rx = db1.get(task_id)
    if data_rx is None:
        return ORJSONResponse(
            {"returnCode": -3, "reason": f"{task_id} is not existed"},
            status_code=404,
        )

    data_rx = orjson.loads(data_rx)

    if data_rx["result"]["status"] in (10, 20, 50):
        return data_rx

    # 완료 상태: 다운로드 경로 추가
    data_rx["result"]["mout"] = f"/download/{task_id}/mout"
    data_rx["result"]["pout"] = f"/download/{task_id}/pout"
    data_rx["result"]["prob_filename"] = f"/download/{task_id}/prob_filename"
    return data_rx


# ── 파일 다운로드 (결주/도복) ────────────────────────────────────
@app.get("/download/{task_id}/{outname}")
async def download_predict(task_id: str, outname: str):
    """결과 파일 다운로드"""
    utils.delete_old_files("./tmp/", 7)
    utils.delete_old_files("./static/", 7)

    for ext in ("tif", "json"):
        path = f"static/{task_id}/{outname}.{ext}"
        if os.path.isfile(path):
            return FileResponse(path)

    return ORJSONResponse(
        {"returnCode": 404, "reason": "File not found"},
        status_code=404,
    )


# ── 파일 다운로드 (병해충) ──────────────────────────────────────
@app.get("/download_storage/{storage_id}/{outname}")
async def download_predict_storage(storage_id: str, outname: str):
    """병해충 결과 파일 다운로드"""
    utils.delete_old_files("./tmp/", 7)
    utils.delete_old_files("./static/", 7)

    sid = int(storage_id)
    base = f"static/blight/{sid // 100000}/{sid // 1000}/{sid}"
    for ext in ("json", "jpg", "png"):
        path = f"{base}/{outname}.{ext}"
        if os.path.isfile(path):
            return FileResponse(path)

    return ORJSONResponse(
        {"returnCode": 404, "reason": "File not found"},
        status_code=404,
    )


# ── 작업 삭제 ───────────────────────────────────────────────────
@app.delete("/predict/{task_id}/delete")
async def predict_delete(task_id: str):
    """작업 및 관련 파일 삭제"""
    for base in ("./tmp/", "./static/"):
        path = base + task_id
        if os.path.isdir(path):
            shutil.rmtree(path)
            db1.delete(task_id)
            return {"returnCode": 200, "reason": f"Task with id {task_id} is successfully removed"}
        if os.path.isfile(path + ".tif"):
            os.remove(path + ".tif")
            db1.delete(task_id)
            return {"returnCode": 200, "reason": f"Task with id {task_id} is successfully removed"}

    return {"returnCode": -3, "reason": f"{task_id} is not existed"}


# ── 작업 취소 ───────────────────────────────────────────────────
@app.delete("/predict/{task_id}/cancel")
async def predict_cancel(task_id: str):
    """대기 중인 작업 취소"""
    data_rx = db1.get(task_id)
    if data_rx is None:
        return {"returnCode": -3, "reason": f"{task_id} is not existed"}

    data_rx = orjson.loads(data_rx)
    db0.zremrangebyscore("data_queue", data_rx["timestamp"], data_rx["timestamp"])
    data_rx["result"]["status"] = 50
    db1.set(task_id, orjson.dumps(data_rx))

    return {"returnCode": 200, "reason": f"Task with id {task_id} is successfully canceled"}
