#!/bin/bash
# NVIDIA Container Toolkit 설치
# 설치 후 docker run --gpus all 옵션으로 GPU 사용 가능
#
# [참고] 기존 --runtime=nvidia 대신 --gpus all 사용 권장 (Docker 19.03+)
# docker-compose.yml에서는 deploy.resources.reservations.devices로 설정

distribution=$(
  . /etc/os-release
  echo $ID$VERSION_ID
)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker
