"""요청/응답 스키마 - dataclass + orjson 기반

[왜 dataclass를 사용하는가?]
- dict 리터럴: 오타나 키 불일치를 런타임 전까지 발견 불가
- dataclass: 필드명이 코드에서 강제되므로 IDE 자동완성 + 타입 검사 지원
- orjson.dumps()가 dataclass를 직접 직렬화 가능
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict


# ── Redis 큐 데이터 ─────────────────────────────────────────────

@dataclass
class TileMeta:
    tilesize: int
    scale: int
    rows: int
    cols: int


@dataclass
class OutputFlags:
    mout: bool
    pout: bool


@dataclass
class TaskData:
    """Redis 큐에 넣을 작업 데이터 (data_tx)"""
    uuid: str
    storage_id: int
    filepath: str
    meta: TileMeta
    flags: OutputFlags
    type: str
    crop: str
    gsd: float

    def serialize(self) -> bytes:
        return __import__("orjson").dumps(asdict(self))


# ── 작업 결과 ────────────────────────────────────────────────────

@dataclass
class TaskResult:
    """작업 결과 상태"""
    width: int
    height: int
    network_model: str = "u-net"
    number_of_tiles: int = 0
    status: int = 10

    # 완료 후 채워지는 필드
    process_time: float | None = None
    mout: str | None = None
    pout: str | None = None
    prob_filename: str | None = None


@dataclass
class TaskOutput:
    """Redis에 저장할 작업 출력 (output_tx)"""
    uuid: str
    storage_id: int
    timestamp: float
    result: TaskResult
    type: str
    crop: str
    source_filename: str
    upload_id: int
    gsd: float

    def serialize(self) -> bytes:
        return __import__("orjson").dumps(asdict(self))


# ── 시스템 정보 ─────────────────────────────────────────────────

@dataclass
class SystemInfo:
    sys_info: dict
    cpu_info: dict
    mem_info: dict


# ── 분석 결과 ───────────────────────────────────────────────────

@dataclass
class AnalysisResult:
    """단일분류 분석 결과"""
    fmean: float
    stddev: float
    pxlrate: float
    count_loss: float | None = None


@dataclass
class MultiClassResult:
    """다중분류 클래스별 분석 결과"""
    width: int
    height: int
    result_analysis: dict  # 기존 API 호환을 위해 dict 유지
    prob_threshold: float
