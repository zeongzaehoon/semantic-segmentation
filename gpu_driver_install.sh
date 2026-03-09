# NVIDIA GPU DRIVER 설치
# PyTorch 2.1.0 + CUDA 12.1 사용 시 driver 530 이상 필요
#
# [TF 원본: driver 510 + CUDA 11.8]
# [PyTorch: driver 530+ + CUDA 12.1]

# GPG Key 등록
sudo apt-key adv --fetch-keys http://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub

# NVIDIA GPU DRIVER 공식 배포처 PPA에서 설치
sudo add-apt-repository ppa:graphics-drivers/ppa
sudo apt-get update
sudo apt-cache search nvidia-driver

# 목록에서 버전 선택 후 설치 (CUDA 12.1 호환: 530 이상)
sudo apt-get install nvidia-driver-530

# 설치 후 리부팅
### 리부팅 전에 서버 내 띄운 서비스가 무엇이 있는지 다 체크, 확인하고 진행
#sudo reboot
