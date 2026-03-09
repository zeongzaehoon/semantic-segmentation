# 다중분류 학습 (blight)
# [TF 원본: multiclass 디렉토리에서 별도 train.pyc 실행]
# [PyTorch: 통합된 train.py에서 -dtype blight으로 다중분류 학습]
docker run --rm -it --gpus all \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/plots:/app/plots \
  sinto-ai-api python train.py -dtype blight -e 1200 -b 16
