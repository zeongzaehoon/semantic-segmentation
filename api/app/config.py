"""서버 설정값 모음"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Paths:
    output: str = "static/"
    model: str = "models/"
    tmp: str = "tmp/"


@dataclass(frozen=True)
class RedisConfig:
    host: str = "redis"
    port: int = 6379


# 상수 인스턴스
PATHS = Paths()
REDIS = RedisConfig()
