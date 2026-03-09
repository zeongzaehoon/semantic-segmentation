FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# 타임존 설정
RUN ln -snf /usr/share/zoneinfo/Asia/Seoul /etc/localtime && echo "Asia/Seoul" > /etc/timezone

# OpenCV 의존성
RUN apt-get update && \
    apt-get install -y --no-install-recommends libsm6 libxext6 libxrender-dev libgl1 && \
    rm -rf /var/lib/apt/lists/*

# uv 설치 (pip 대비 10~100배 빠른 Python 패키지 매니저)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# 의존성 설치
# 베이스 이미지가 conda 환경이므로 uv sync(새 venv 생성)는 부적합
# uv export로 lockfile → requirements.txt 변환 후, pip으로 conda 환경에 설치
COPY pyproject.toml uv.lock /tmp/
RUN cd /tmp && uv export --frozen --no-dev --no-hashes -o requirements.txt && \
    pip install --no-cache-dir -r requirements.txt

# 앱 복사
COPY app/*.py /app/
COPY gunicorn.conf.py /app/gunicorn.conf.py
COPY entry.sh /app/entry.sh

WORKDIR /app

# 모델 파일은 볼륨 마운트 또는 별도 복사
# COPY app/models/*.pt /app/models/
RUN mkdir -p /app/tmp /app/static /app/models

ENV PYTHONUNBUFFERED=1

# entry.sh: worker.py(백그라운드) + gunicorn(포그라운드) 동시 실행
CMD ["bash", "/app/entry.sh"]
