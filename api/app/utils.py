"""이미지 처리 유틸리티

핵심 로직(타일링, 조립, 후처리)은 TF 원본과 동일하게 유지.
변경사항: json → orjson, werkzeug → 직접 저장
"""

import math
import os
import shutil
from datetime import datetime
from itertools import product

import cv2
import numpy as np
import orjson
import rasterio
from rasterio import Affine
from rasterio.plot import reshape_as_image, reshape_as_raster


# ── 타일링 (원본 그대로) ────────────────────────────────────────

def make_tiles(img: np.ndarray, tilesize: int, stride_ratio: float = 0.5):
    """이미지를 tilesize 크기의 타일로 분할 (generator)"""
    stride = int(tilesize * stride_ratio)
    for x, y in product(range(0, img.shape[1], stride), range(0, img.shape[0], stride)):
        tile = img[y: y + tilesize, x: x + tilesize]
        if tile.shape[0] == tilesize and tile.shape[1] == tilesize:
            yield tile


def assemble_tiles(tiles: np.ndarray, n_row: int, n_col: int, tilesize: int) -> np.ndarray:
    """타일 배열을 하나의 큰 이미지로 재조립"""
    canvas = np.zeros((n_row * tilesize, n_col * tilesize, 1), dtype=np.float32)
    for col, row in product(range(n_col), range(n_row)):
        canvas[
            row * tilesize: (row + 1) * tilesize,
            col * tilesize: (col + 1) * tilesize,
        ] = tiles[col * n_row + row]
    return np.squeeze(canvas)


# ── 이미지 전처리 (원본 로직 유지) ──────────────────────────────

def prepare_img(detect_type: str, filepath: str, tilesize: int, scale: int):
    """3채널 이미지, 알파 채널, 프로파일 준비

    Returns:
        (img_bgr, img_alpha, profile, size, tilesize)
    """
    if detect_type in ("lodge", "loss"):
        with rasterio.open(filepath) as data:
            # lodge일 때 타일 크기 보정
            if detect_type == "lodge" and (
                tilesize < data.profile["width"] or tilesize < data.profile["height"]
            ):
                tilesize = 256

            origin = data.read()
            img = reshape_as_image(origin)
            size = img.shape
            n_row = max(img.shape[0] // tilesize, 1)
            n_col = max(img.shape[1] // tilesize, 1)
            new_width = tilesize * n_col
            new_height = tilesize * n_row

            delta_w = tilesize - img.shape[1]
            delta_h = tilesize - img.shape[0]

            if delta_w <= 0 or delta_h <= 0:
                img = img[:new_height, :new_width]
            else:
                # 타일 크기보다 작은 이미지: 패딩 추가
                top, bottom = delta_h // 2, delta_h - (delta_h // 2)
                left, right = delta_w // 2, delta_w - (delta_w // 2)
                img = cv2.copyMakeBorder(
                    img, top, bottom, left, right,
                    cv2.BORDER_CONSTANT, value=[0, 0, 0],
                )
                M = np.float32([[1, 0, -left], [0, 1, -top]])
                img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

            img_rgb = img[:, :, :3]
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            img_alpha = img[:, :, -1]
            profile = data.profile
            profile["width"] = new_width // scale
            profile["height"] = new_height // scale
            win = rasterio.windows.Window(0, 0, new_width, new_height)
            profile["transform"] = data.window_transform(win) * Affine.scale(scale)

    elif detect_type in ("blight", "gcp_lt", "lodge_single"):
        # IMREAD_UNCHANGED: 원본 채널 그대로 읽음 (RGBA면 4채널, BGR이면 3채널)
        # 원본 TF 코드는 IMREAD_COLOR(3채널 강제)로 alpha를 못 읽는 버그가 있었음
        data = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        img = data
        size = img.shape
        n_row = size[0] // tilesize
        n_col = size[1] // tilesize
        new_width = tilesize * n_col
        new_height = tilesize * n_row
        img = img[:new_height, :new_width]
        img_bgr = img[:, :, :3]
        # 4채널(BGRA)이면 alpha 추출, 3채널이면 불투명(255)으로 채움
        if img.shape[2] == 4:
            img_alpha = img[:, :, 3]
        else:
            img_alpha = np.full(img.shape[:2], 255, dtype=np.uint8)
        profile = ""
    else:
        raise ValueError(f"Unknown detect_type: {detect_type}")

    return img_bgr, img_alpha, profile, size, tilesize


# ── 파일 저장 ───────────────────────────────────────────────────

def save_upload(content: bytes, task_id: str) -> str:
    """업로드 파일 저장 후 경로 반환"""
    filepath = f"tmp/{task_id}.tif"
    os.makedirs("tmp", exist_ok=True)
    with open(filepath, "wb") as f:
        f.write(content)
    return filepath


# ── TIF 쓰기 (원본 그대로) ──────────────────────────────────────

def write_tif(img: np.ndarray, profile, path: str):
    """GeoTIFF 파일 저장"""
    img = reshape_as_raster(img)
    with rasterio.open(path, "w+", **profile) as dst:
        dst.write(img)


# ── 결과 생성 (원본 로직 유지) ──────────────────────────────────

def make_mout(prob_norm, img_bgr, scale, alpha, profile, size, output_path):
    """단일분류 마스크 이미지 생성"""
    mout = cv2.applyColorMap(prob_norm, cv2.COLORMAP_PARULA)
    mout_img = cv2.addWeighted(img_bgr, 0.5, mout, 0.5, 0)
    mout_img = cv2.resize(mout_img, (0, 0), fx=1 / scale, fy=1 / scale)

    if profile != "":
        mout_rgb = cv2.cvtColor(mout_img, cv2.COLOR_BGR2RGB)
        mout_tif = cv2.merge((mout_rgb, alpha))
        profile.update({"count": 4})
        write_tif(mout_tif, profile, output_path + "mout.tif")
    else:
        mout_img = cv2.merge((mout_img, alpha))
        cv2.imwrite(output_path + "mout.png", mout_img)


def make_json(prob, alpha, storage_id, output_path, prob_threshold, gsd, detect_type):
    """단일분류 분석 결과 JSON 생성"""
    prob = np.float32(prob)
    fpixel = alpha[alpha > 0].size
    fsum = (
        np.sum(prob[alpha > 0])
        if alpha.shape == prob.shape
        else np.sum(prob[prob > prob_threshold])
    )
    fmean = fsum / fpixel
    count_pixel = np.size(prob[prob > prob_threshold])
    fpxlrate = count_pixel / fpixel

    ftotal = np.sum((fmean - prob) ** 2)
    fstddev = math.sqrt(ftotal / (fpixel - 1))

    result = {
        "storage_id": storage_id,
        detect_type: {
            "pixel": fpixel,
            "resultAnalisys": {
                "fmean": round(fmean, 5),
                "stddev": fstddev,
                "pxlrate": fpxlrate,
            },
            "prob_thresold": prob_threshold,
        },
    }

    if detect_type == "loss":
        annotation_pixel = 500
        default_gsd = 1.1
        if gsd == default_gsd:
            count_loss = count_pixel // annotation_pixel if count_pixel > annotation_pixel else 0
        else:
            pixel_ratio = gsd / default_gsd
            count_loss_pixel_size = annotation_pixel * pixel_ratio
            count_loss = (
                count_pixel // count_loss_pixel_size
                if count_pixel > count_loss_pixel_size
                else 0
            )
        result[detect_type]["resultAnalisys"]["count_loss"] = count_loss

    # orjson: Rust 기반 JSON 라이브러리 (json 대비 2~10배 빠름)
    with open(output_path + "prob.json", "wb") as f:
        f.write(orjson.dumps(result))


def make_json_multi(prob_per, output_path, prob_threshold, detect_type):
    """다중분류 분석 결과 JSON 생성"""
    class_list = ["mark", "ill", "moth", "stinkbug", "caterpillar"]
    json_bf = {}
    for p, name in zip(prob_per, class_list):
        p = np.float32(p)
        width, height = p.shape[1], p.shape[0]
        fsum = np.sum(p)
        fpixel = np.size(p)
        fmean = fsum / fpixel
        count_pixel = np.size(p[p > prob_threshold])
        fpxlrate = count_pixel / fpixel
        ftotal = np.sum((fmean - p) ** 2)
        fstddev = math.sqrt(ftotal / (fpixel - 1))
        json_bf[name] = {
            "width": width,
            "height": height,
            "resultAnalisys": {
                "fmean": round(fmean, 5),
                "stddev": fstddev,
                "pxlrate": fpxlrate,
            },
            "prob_thresold": prob_threshold,
        }

    with open(output_path + "prob.json", "wb") as f:
        f.write(orjson.dumps(json_bf))


def make_jpg(prob_jpg, prob_per, filepath, output_path, n_classes):
    """다중분류 결과 이미지 생성 (blight용)"""
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)
    indexes = []
    for c in range(1, n_classes):
        where = np.where(prob_jpg == c)
        index = [[where[0][i], where[1][i]] for i in range(len(where[0]))]
        indexes.append(index)

    mark_bgr = np.float32([[0, 0, 255], [91, 91, 255], [142, 142, 255], [184, 184, 255]])
    ill_bgr = np.float32([[255, 0, 0], [255, 100, 0], [255, 142, 0], [255, 184, 0]])
    moth_bgr = np.float32([[255, 0, 174], [255, 100, 200], [255, 140, 220], [255, 180, 230]])
    stinkbug_bgr = np.float32([[0, 150, 255], [70, 180, 255], [120, 200, 255], [170, 220, 255]])
    caterpillar_bgr = np.float32([[133, 133, 133], [188, 188, 188], [210, 210, 210], [240, 240, 240]])
    color_list = [mark_bgr, ill_bgr, moth_bgr, stinkbug_bgr, caterpillar_bgr]

    for p, index, color in zip(prob_per, indexes, color_list):
        for i in index:
            if p[i[0], i[1]] >= 0.8:
                img[i[0], i[1]] = color[0]
            elif p[i[0], i[1]] >= 0.65:
                img[i[0], i[1]] = color[1]
            elif p[i[0], i[1]] >= 0.5:
                img[i[0], i[1]] = color[2]
            else:
                img[i[0], i[1]] = color[3]

    cv2.imwrite(output_path + "mout.jpg", img)


# ── 유틸리티 ────────────────────────────────────────────────────

def get_size(raw_bytes: int, suffix: str = "B") -> str:
    """바이트를 읽기 좋은 단위로 변환 (1253656 → '1.20MB')"""
    factor = 1024
    for unit in ("", "K", "M", "G", "T", "P"):
        if raw_bytes < factor:
            return f"{raw_bytes:.2f}{unit}{suffix}"
        raw_bytes /= factor


def delete_old_files(path_target: str, days_elapsed: int):
    """지정 경과일 이상 된 파일/디렉토리 삭제"""
    try:
        threshold = datetime.now().timestamp() - (days_elapsed * 86400)
        for f in os.listdir(path_target):
            if f == "blight":
                continue
            full_path = os.path.join(path_target, f)
            if os.stat(full_path).st_mtime < threshold:
                if os.path.isfile(full_path):
                    os.remove(full_path)
                elif os.path.isdir(full_path):
                    shutil.rmtree(full_path)
    except (PermissionError, FileNotFoundError):
        pass
