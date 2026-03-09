"""예측 워커 - Redis 큐에서 작업을 가져와 PyTorch 모델로 추론

[TF 원본: app_predict.py]
- TF의 load_model() → PyTorch의 load_unet()
- TF의 model.predict(tiles) → PyTorch의 model(tensor)
- TF의 ConfigProto/Session → PyTorch의 torch.device

핵심 변경: TF → PyTorch 추론 파이프라인
이미지 처리 로직(타일링, 조립, 후처리)은 그대로 유지
"""

import logging
import os
import time

import cv2
import numpy as np
import orjson
import redis
import torch

import utils
from config import PATHS, REDIS
from model import load_unet

logger = logging.getLogger(__name__)

db0 = redis.StrictRedis(host=REDIS.host, port=REDIS.port, db=0)
db1 = redis.StrictRedis(host=REDIS.host, port=REDIS.port, db=1)


def get_device() -> torch.device:
    """사용 가능한 디바이스 자동 감지

    [TF 원본]
        config = ConfigProto()
        config.gpu_options.allow_growth = True
        sess = Session(config=config)
        set_session(sess)

    [PyTorch 차이점]
    - TF: ConfigProto로 GPU 메모리 설정, Session으로 실행 컨텍스트 생성
    - PyTorch: torch.device로 간단하게 디바이스 지정
    - PyTorch는 GPU 메모리를 필요할 때만 할당 (TF의 allow_growth와 유사)
    - os.environ['Process'] == 'CPU' 체크도 동일하게 지원
    """
    if os.environ.get("Process") == "CPU":
        return torch.device("cpu")

    # torch.cuda.is_available(): CUDA GPU 사용 가능 여부
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def predict_process():
    """메인 예측 루프

    [TF 원본: predict_process() 함수와 동일한 흐름]
    1. Redis 큐에서 작업 데이터 가져오기
    2. 모델 로드
    3. 이미지 전처리 (타일링)
    4. 모델 추론
    5. 후처리 (타일 조립, 결과 이미지/JSON 생성)
    6. Redis에 결과 상태 업데이트
    """
    device = get_device()
    logger.info(f"predict_process started on device: {device}")

    while True:
        # ── 1. Redis 큐에서 작업 가져오기 ────────────────────
        # main.py에서 TaskData.serialize()로 저장한 데이터를 꺼냄
        try:
            data = db0.zpopmin("data_queue")[0][0]
            data = orjson.loads(data)
        except (IndexError, Exception):
            time.sleep(1)
            continue

        start_time = time.time()

        # TaskData 필드명으로 접근 (schemas.py와 일치)
        task_id = data["uuid"]
        filepath = data["filepath"]
        tilesize = data["meta"]["tilesize"]
        scale = data["meta"]["scale"]
        detect_type = data["type"]
        crop = data["crop"]
        storage_id = data["storage_id"]
        gsd = data["gsd"]
        mout_flag = data["flags"]["mout"]
        pout_flag = data["flags"]["pout"]

        # TaskOutput을 Redis에서 가져옴 (main.py에서 TaskOutput.serialize()로 저장)
        try:
            output_tx = orjson.loads(db1.get(task_id))
        except Exception:
            time.sleep(1)
            continue

        # ── 2. 모델 로드 ─────────────────────────────────────
        # [TF 원본]
        #   model = load_model(f"models/model-256-256-0.4_{detectType}.h5")
        #
        # [PyTorch]
        #   .h5 → .pt 파일 형식 변경
        #   n_classes: blight는 다중분류(6), 나머지는 이진분류(1)
        n_classes = 6 if detect_type == "blight" else 1
        model_path = PATHS.model + f"model-256-256-0.4_{detect_type}.pt"
        try:
            model = load_unet(model_path, n_classes=n_classes, device=str(device))
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            continue

        # 상태 업데이트: 처리 중 (20)
        # TaskResult 필드명 사용: "status"
        output_tx["result"]["status"] = 20
        db1.set(task_id, orjson.dumps(output_tx))

        # ── 3. 이미지 전처리 ─────────────────────────────────
        img, alpha, profile, size, tilesize = utils.prepare_img(
            detect_type, filepath, tilesize, scale
        )

        # 타일링
        if size[1] <= tilesize:
            tiles = np.expand_dims(img, axis=0)
        else:
            tiles = np.array([t for t in utils.make_tiles(img, tilesize=tilesize, stride_ratio=1.0)])

        try:
            # ── 4. PyTorch 추론 ──────────────────────────────
            # [TF 원본]
            #   prediction = model.predict(tiles)
            #   # tiles: (N, H, W, C) numpy 배열을 직접 전달
            #
            # [PyTorch 차이점]
            # - numpy (N,H,W,C) → torch tensor (N,C,H,W)로 변환 필요
            # - TF는 NHWC (채널 마지막), PyTorch는 NCHW (채널 두번째)
            # - torch.no_grad(): 추론 시 그래디언트 계산 비활성화 (메모리 절약)
            # - .cpu().numpy(): GPU 텐서를 CPU로 옮기고 numpy로 변환

            # (N, H, W, C) → (N, C, H, W) 축 변환
            # np.transpose의 (0,3,1,2): 배치,채널,높이,너비 순서로 재배열
            tiles_tensor = torch.from_numpy(
                np.transpose(tiles, (0, 3, 1, 2)).astype(np.float32)
            ).to(device)

            # torch.no_grad(): 역전파 계산을 비활성화
            # TF에서는 model.predict()가 자동으로 학습 모드 OFF
            # PyTorch에서는 명시적으로 no_grad() 컨텍스트 사용
            with torch.no_grad():
                prediction = model(tiles_tensor)

            # (N, C, H, W) → (N, H, W, C) : TF 원본의 출력 형태로 복원
            prediction = prediction.cpu().numpy().transpose(0, 2, 3, 1)

            if len(prediction) < 1:
                logger.warning("No prediction data")
                continue

            n_row = img.shape[0] // tilesize
            n_col = img.shape[1] // tilesize

            # ── 5. 후처리 (원본 로직 그대로) ─────────────────
            if detect_type == "blight":
                n_classes = prediction.shape[-1]
                pred_jpg = np.argmax(prediction, axis=-1)
                pred_jpg = pred_jpg.reshape(
                    prediction.shape[0], prediction.shape[1], prediction.shape[2], -1
                )
                prob_jpg = utils.assemble_tiles(pred_jpg, n_row, n_col, tilesize)

                sep_image_class = lambda x: utils.assemble_tiles(
                    prediction[:, :, :, x: x + 1], n_row, n_col, tilesize
                )
                prob_per = [sep_image_class(c) for c in range(1, n_classes)]

                output_path = (
                    PATHS.output
                    + f"{detect_type}/{storage_id // 100000}/{storage_id // 1000}/{storage_id}/"
                )

                if mout_flag:
                    try:
                        utils.make_jpg(prob_jpg, prob_per, filepath, output_path, n_classes)
                    except Exception:
                        logger.exception("make_jpg error")
                if pout_flag:
                    try:
                        prob_threshold = 1 / prediction.shape[-1]
                        utils.make_json_multi(prob_per, output_path, prob_threshold, detect_type)
                    except Exception:
                        logger.exception("make_json_multi error")

            else:
                # 단일분류 결과
                prob = utils.assemble_tiles(prediction, n_row, n_col, tilesize)
                prob_norm = cv2.normalize(
                    prob, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U
                )
                alpha = cv2.resize(alpha, (0, 0), fx=1 / scale, fy=1 / scale)
                output_path = PATHS.output + f"{task_id}/"

                if mout_flag:
                    try:
                        utils.make_mout(prob_norm, img[:, :, :3], scale, alpha, profile, size, output_path)
                    except Exception:
                        logger.exception("make_mout error")
                if pout_flag:
                    try:
                        utils.make_json(prob, alpha, storage_id, output_path, 0.5, gsd, detect_type)
                    except Exception:
                        logger.exception("make_json error")

            status = 40
            process_time = float(f"{time.time() - start_time:.2f}")
            logger.info(f"task_id:{task_id} completed in {process_time}s")

        except Exception:
            logger.exception("prediction failed")
            status = 30
            process_time = -1

        # ── 6. 결과 상태 업데이트 ────────────────────────────
        # TaskResult 필드명 사용: "status", "process_time"
        output_tx["result"]["status"] = status
        output_tx["result"]["process_time"] = process_time
        db1.set(task_id, orjson.dumps(output_tx))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    predict_process()
