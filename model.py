"""
model.py: 손글씨 숫자를 알아보는 신경망 두 가지

  CNN (합성곱 신경망): 사진에 특화된 신경망이에요.
       5×5 크기의 작은 '필터'가 사진 위를 훑고 다니면서 선, 모서리, 곡선 같은 무늬를 찾아요.
  MLP (보통 신경망): neural-basics에서 만든 것과 같은 종류예요.
       28×28 사진을 784개 숫자로 쭉 펴서 넣어요. CNN과 비교해 보려고 넣어 뒀어요.

학습(train.py)과 앱(app.py)이 둘 다 이 파일을 써요.
"""

import torch
from torch import nn

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081     # MNIST 사진 밝기의 평균과 표준편차


def normalize(x):
    """밝기 0~1인 사진을 평균 0 근처로 옮겨요. 신경망이 숫자 범위가 고를 때 더 잘 배워요."""
    return (x - MNIST_MEAN) / MNIST_STD


class DigitCNN(nn.Module):
    kind = "cnn"

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)    # 1층: 5×5 필터 16개
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)   # 2층: 5×5 필터 32개 (1층 결과 16장을 한꺼번에 봐요)
        self.pool = nn.MaxPool2d(2)                                 # 2×2칸 중 가장 큰 값만 남겨서 크기를 반으로
        self.fc = nn.Linear(32 * 7 * 7, 128)                        # 찾은 무늬들을 모아서 판단하는 층
        self.out = nn.Linear(128, 10)                               # 0~9 점수 10개

    def forward(self, x, keep=None):
        """
        x: (사진 수, 1, 28, 28), 밝기 0~1
        keep에 빈 dict를 넘기면 중간 결과를 담아 줘요 (앱에서 그림으로 보여 주려고).
        """
        x = normalize(x)
        f1 = torch.relu(self.conv1(x))       # (n, 16, 28, 28): 필터마다 "이 무늬를 찾은 곳" 지도 한 장
        x = self.pool(f1)                    # (n, 16, 14, 14)
        f2 = torch.relu(self.conv2(x))       # (n, 32, 14, 14): 1층 무늬들을 조합한 더 복잡한 무늬
        x = self.pool(f2)                    # (n, 32, 7, 7)
        x = torch.relu(self.fc(x.flatten(1)))
        logits = self.out(x)                 # 숫자마다 점수. softmax를 거치면 확률이 돼요.
        if keep is not None:
            keep["layer1"], keep["layer2"] = f1, f2
        return logits


class DigitMLP(nn.Module):
    kind = "mlp"

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)   # 1층: 뉴런 128개. 뉴런마다 784칸 전체를 한꺼번에 봐요.
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 10)

    def forward(self, x, keep=None):
        x = normalize(x).flatten(1)          # 28×28 사진을 784개 숫자 한 줄로 쭉 펴요 (모양 정보가 사라져요)
        h1 = torch.relu(self.fc1(x))
        h2 = torch.relu(self.fc2(h1))
        logits = self.out(h2)
        if keep is not None:
            keep["layer1"] = h1
        return logits


MODELS = {"cnn": DigitCNN, "mlp": DigitMLP}


def pick_device():
    """쓸 수 있는 가장 빠른 계산 장치를 골라요. 그래서 Colab(GPU)에서도 코드를 안 고쳐도 돼요."""
    if torch.cuda.is_available():
        return torch.device("cuda")          # 엔비디아 GPU (Colab 등)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")           # 인텔 GPU (전용 PyTorch를 설치했을 때만)
    if torch.backends.mps.is_available():
        return torch.device("mps")           # 맥의 GPU
    return torch.device("cpu")


def save_brain(path, model, info):
    torch.save({"kind": model.kind, "state": model.state_dict(), "info": info}, path)


def load_brain(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = MODELS[data["kind"]]()
    model.load_state_dict(data["state"])
    model.eval()
    return model, data["info"]
