"""
PyTorch U-Net 모델 - Semantic Segmentation

[TF vs PyTorch 비교]
- TF: Keras의 함수형 API로 레이어를 체이닝 (Conv2D(...)(x))
- PyTorch: nn.Module을 상속하여 __init__에서 레이어 정의, forward에서 연결

원본 TF 모델: singleclass/model.py, multiclass/model.py
구조는 동일하게 유지: 4단계 encoder + bottleneck + 4단계 decoder + skip connection
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2D + BatchNorm + ReLU 블록 (2회 반복)

    [TF 원본]
        conv = Conv2D(channels, (3,3), activation="relu", padding="same")(x)
        conv = BatchNormalization()(conv)
        conv = Conv2D(channels, (3,3), activation="relu", padding="same")(conv)
        conv = BatchNormalization()(conv)

    [PyTorch 차이점]
    - TF Conv2D: padding="same"이 자동으로 입출력 크기를 맞춰줌
    - PyTorch Conv2d: padding=1로 직접 지정 (3x3 커널일 때 same padding = 1)
    - TF BatchNormalization: 기본적으로 채널이 마지막 축 (NHWC)
    - PyTorch BatchNorm2d: 기본적으로 채널이 두 번째 축 (NCHW)
    - TF에서는 activation="relu"를 Conv2D 파라미터로 전달
    - PyTorch에서는 nn.ReLU()를 별도 레이어로 추가
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # nn.Sequential: 여러 레이어를 순서대로 묶어주는 컨테이너
        # TF의 체이닝 방식 대신 Sequential로 깔끔하게 정리
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),  # inplace=True: 메모리 절약 (입력 텐서를 직접 수정)
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [TF vs PyTorch - forward 메서드]
        - TF: __call__이 자동으로 호출됨 (함수형 API에서는 레이어(입력) 형태)
        - PyTorch: forward()를 정의하면, model(x) 호출 시 자동으로 forward(x) 실행
        """
        return self.block(x)


class UNet(nn.Module):
    """U-Net 모델 (Semantic Segmentation)

    [TF 원본 구조와 동일]
    - Encoder: 4단계 다운샘플링 (MaxPool2D)
    - Bottleneck: 가장 깊은 레이어
    - Decoder: 4단계 업샘플링 (ConvTranspose2d) + Skip Connection
    - Output: 1x1 Conv로 클래스 수만큼 채널 출력

    [TF vs PyTorch 비교 - 모델 정의 방식]
    - TF: unet_drop() 함수가 Model 객체를 반환
    - PyTorch: nn.Module을 상속한 클래스로 정의

    Args:
        n_classes: 출력 클래스 수
            - 1이면 singleclass (sigmoid, binary_crossentropy)
            - 2 이상이면 multiclass (softmax, categorical_crossentropy)
        maxchannel: 최대 채널 수 (bottleneck). 기본값 512
            - TF 원본과 동일: encoder에서 maxchannel//16 → maxchannel로 증가

    [TF 원본에서는 singleclass/multiclass가 별도 파일]
    - singleclass/model.py: Conv2D(1, activation='sigmoid')
    - multiclass/model.py: Conv2D(n_classes, activation='softmax')
    → PyTorch에서는 n_classes 파라미터로 통합
    """

    def __init__(self, n_classes: int = 1, maxchannel: int = 512):
        super().__init__()
        self.n_classes = n_classes

        # ── Encoder (다운샘플링) ─────────────────────────────
        # TF 원본과 동일한 채널 구조: maxchannel//16 → //8 → //4 → //2 → maxchannel
        self.enc1 = ConvBlock(3, maxchannel // 16)
        self.enc2 = ConvBlock(maxchannel // 16, maxchannel // 8)
        self.enc3 = ConvBlock(maxchannel // 8, maxchannel // 4)
        self.enc4 = ConvBlock(maxchannel // 4, maxchannel // 2)

        # MaxPool2d: 2x2 윈도우로 공간 크기를 절반으로 줄임
        # TF의 MaxPool2D((2,2))와 동일
        self.pool = nn.MaxPool2d(2)

        # Dropout: TF 원본과 동일한 위치, 동일한 비율 (0.2)
        self.drop = nn.Dropout2d(0.2)

        # ── Bottleneck ───────────────────────────────────────
        self.bottleneck = ConvBlock(maxchannel // 2, maxchannel)

        # ── Decoder (업샘플링) ───────────────────────────────
        # ConvTranspose2d: TF의 Conv2DTranspose와 동일
        # kernel_size=2, stride=2 → 공간 크기를 2배로 키움
        #
        # [TF 원본]
        #   up6 = Conv2DTranspose(maxchannel//2, (2,2), strides=(2,2), padding="same")(conv5)
        #   up6 = concatenate([up6, conv4])
        #
        # [PyTorch 차이점]
        # - TF의 concatenate → PyTorch의 torch.cat
        # - TF는 채널이 마지막 축(axis=-1)에서 concat
        # - PyTorch는 채널이 두 번째 축(dim=1)에서 concat
        self.up4 = nn.ConvTranspose2d(maxchannel, maxchannel // 2, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(maxchannel, maxchannel // 2)  # concat 후 채널이 2배

        self.up3 = nn.ConvTranspose2d(maxchannel // 2, maxchannel // 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(maxchannel // 2, maxchannel // 4)

        self.up2 = nn.ConvTranspose2d(maxchannel // 4, maxchannel // 8, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(maxchannel // 4, maxchannel // 8)

        self.up1 = nn.ConvTranspose2d(maxchannel // 8, maxchannel // 16, kernel_size=2, stride=2)
        # concat 후: up1 출력(ch//16) + e1(ch//16) = ch//8
        self.dec1 = ConvBlock(maxchannel // 8, maxchannel // 16)

        # ── Output Layer ─────────────────────────────────────
        # 1x1 Conv: 채널 수를 n_classes로 줄임
        # TF 원본: Conv2D(n_classes, (1,1), activation="sigmoid"/"softmax")
        #
        # [PyTorch 차이점]
        # - TF에서는 activation을 Conv2D 파라미터로 지정
        # - PyTorch에서는 Conv2d와 activation을 분리
        # - sigmoid/softmax는 forward()에서 별도 적용
        self.output_conv = nn.Conv2d(maxchannel // 16, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [TF 원본과의 차이 - 입력 정규화]
        - TF: Lambda(lambda x: x / 255.0) 레이어로 모델 내부에서 정규화
        - PyTorch: forward() 시작에서 직접 나누기
          (또는 전처리 단계에서 수행 - 여기서는 TF 원본과 동일하게 모델 내부에서 처리)
        """
        # 입력 정규화: 0~255 → 0~1 (TF의 Lambda 레이어와 동일)
        x = x / 255.0

        # ── Encoder ──────────────────────────────────────────
        # [TF 원본의 Dropout 위치]
        # pool3 = Dropout(0.2)(pool3)  ← pool3 "이후"에 적용
        # pool4 = Dropout(0.2)(pool4)  ← pool4 "이후"에 적용
        # conv5 = Dropout(0.2)(conv5)  ← bottleneck "이후"에 적용
        #
        # 즉 dropout은 깊은 레이어(pool3, pool4, bottleneck)에서만 사용
        e1 = self.enc1(x)                                # [B, ch//16, H, W]
        e2 = self.enc2(self.pool(e1))                    # [B, ch//8, H/2, W/2]
        e3 = self.enc3(self.pool(e2))                    # [B, ch//4, H/4, W/4]
        e4 = self.enc4(self.drop(self.pool(e3)))         # [B, ch//2, H/8, W/8] ← pool3 후 dropout

        # ── Bottleneck ───────────────────────────────────────
        b = self.bottleneck(self.drop(self.pool(e4)))    # [B, ch, H/16, W/16] ← pool4 후 dropout
        b = self.drop(b)                                  # ← bottleneck 후 dropout

        # ── Decoder + Skip Connection ────────────────────────
        # torch.cat([업샘플링된 텐서, 인코더 특징맵], dim=1)
        # dim=1: 채널 축에서 concat (PyTorch는 NCHW 형식)
        # TF에서는 concatenate([up, conv], axis=-1) (TF는 NHWC 형식)
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d4 = self.drop(d4)

        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d3 = self.drop(d3)

        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        # ── Output ───────────────────────────────────────────
        out = self.output_conv(d1)

        # [TF vs PyTorch - 활성화 함수 적용 시점]
        # - TF: Conv2D(..., activation="sigmoid") → 레이어에 포함
        # - PyTorch: 추론 시 직접 적용 (학습 시에는 loss 함수가 내부적으로 처리)
        #
        # [왜 학습 시에는 sigmoid/softmax를 적용하지 않는가?]
        # - BCEWithLogitsLoss = sigmoid + BCELoss를 합친 것 (수치 안정성 향상)
        # - CrossEntropyLoss = softmax + NLLLoss를 합친 것
        # - 따라서 학습 시에는 raw logit을 loss 함수에 전달
        # - 추론 시에만 sigmoid/softmax 적용
        if not self.training:  # self.training: model.eval() 시 False
            if self.n_classes == 1:
                out = torch.sigmoid(out)  # 이진 분류: 0~1 확률
            else:
                out = torch.softmax(out, dim=1)  # 다중 분류: 클래스별 확률 (채널 축)
        return out


def load_unet(model_path: str, n_classes: int = 1, device: str = "cpu") -> UNet:
    """저장된 모델 가중치를 로드하여 UNet 인스턴스 반환

    [TF 원본]
        model = load_model("models/model-256-256-0.4_lodge.h5")
        # Keras의 load_model은 모델 구조 + 가중치를 한번에 로드

    [PyTorch 차이점]
    - PyTorch는 보통 가중치(state_dict)만 저장/로드
    - 모델 구조는 코드에서 먼저 정의한 후, 가중치를 로드
    - torch.load()로 state_dict를 불러오고, model.load_state_dict()로 적용

    Args:
        model_path: .pt 또는 .pth 파일 경로
        n_classes: 출력 클래스 수
        device: "cpu" 또는 "cuda"
    """
    model = UNet(n_classes=n_classes)

    # torch.load: 저장된 텐서/딕셔너리를 로드
    # map_location: GPU에서 저장한 모델을 CPU에서 로드할 때 필요
    # weights_only=True: 보안을 위해 가중치만 로드 (임의 코드 실행 방지)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # model.eval(): 추론 모드로 전환
    # - Dropout이 비활성화됨 (학습 시에만 동작)
    # - BatchNorm이 학습된 평균/분산 사용 (학습 시에는 배치 통계 사용)
    # TF에서는 model.predict() 호출 시 자동으로 추론 모드
    model.eval()

    # .to(device): 모델을 지정된 디바이스(CPU/GPU)로 이동
    # TF에서는 ConfigProto로 GPU 설정을 했지만,
    # PyTorch에서는 .to("cuda") 또는 .to("cpu")로 간단하게 처리
    return model.to(device)
