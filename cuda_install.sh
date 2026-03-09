# PyTorch 2.1.0 + CUDA 12.1 사용 시 - CUDA 12.1 버전 설치 필요
# (Docker 이미지 pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime 기준)
#
# 설치된 CUDA version 확인
# => nvidia-smi
#
# [TF 원본: CUDA 11.8 필요 (tensorflow_gpu-2.10.0)]
# [PyTorch: CUDA 12.1 필요 (torch 2.1.0)]

# CUDA 12.1 설치 (Ubuntu 20.04 기준)
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/12.1.0/local_installers/cuda-repo-ubuntu2004-12-1-local_12.1.0-530.30.02-1_amd64.deb
sudo dpkg -i cuda-repo-ubuntu2004-12-1-local_12.1.0-530.30.02-1_amd64.deb
sudo cp /var/cuda-repo-ubuntu2004-12-1-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda-12-1
