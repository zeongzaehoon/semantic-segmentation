#!/bin/bash
# API 서버와 예측 워커를 동시에 실행

# 예측 워커 (백그라운드)
python /app/worker.py &

# API 서버 (포그라운드)
gunicorn main:app -c /app/gunicorn.conf.py
