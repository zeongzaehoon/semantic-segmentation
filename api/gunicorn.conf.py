"""Gunicorn + Uvicorn 설정

[기존: uwsgi.ini → 변경: gunicorn + uvicorn worker]

Gunicorn: Python WSGI 서버 (프로세스 매니저 역할)
Uvicorn: ASGI 서버 (비동기 요청 처리)

Gunicorn이 여러 Uvicorn 워커 프로세스를 관리하는 구조:
  Client → Gunicorn(마스터) → Uvicorn Worker 1 (async)
                             → Uvicorn Worker 2 (async)
                             → ...
"""

# Uvicorn의 ASGI 워커 클래스 사용
# 각 워커가 비동기(async) 요청을 처리할 수 있음
worker_class = "uvicorn.workers.UvicornWorker"

# 워커 수: AI 서버는 GPU 메모리 제한이 있으므로 소수 유지
workers = 2

# 바인드 주소
bind = "0.0.0.0:3400"

# 타임아웃: 대용량 이미지 업로드를 위해 넉넉하게
timeout = 300
graceful_timeout = 30

# 로깅
accesslog = "-"
errorlog = "-"
loglevel = "info"
