# 단일분류 학습 (lodge, loss)
# [TF 원본: singleclass 디렉토리에서 train.pyc 실행]
# [PyTorch: 통합된 train.py에서 -dtype으로 분류 타입 지정]
docker run --rm -it --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/plots:/app/plots \
  sinto-ai-api python train.py -dtype loss -e 1200 -b 16
