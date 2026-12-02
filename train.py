"""
train.py: 손글씨 숫자 학습

    python train.py                  # CNN을 3바퀴 학습 (처음 실행하면 MNIST를 자동으로 내려받아요)
    python train.py --epochs 5       # 5바퀴 학습
    python train.py --model mlp      # 비교용: 사진을 쭉 펴서 넣는 보통 신경망

GPU가 있으면 알아서 GPU를 써요. 그래서 Colab에서도 코드를 고치지 않고 돌릴 수 있어요.
다 배우면 brains/ 폴더에 뇌 파일(cnn.pt 또는 mlp.pt)을 저장해요. app.py가 이 파일을 불러와요.

neural-basics에서 손으로 짰던 네 단계가 아래 학습 반복문에 그대로 있어요.
  ① 순전파  ② 오차  ③ 역전파  ④ 가중치 고치기
다른 점은 ③을 PyTorch가 자동으로 해 준다는 것뿐이에요 (loss.backward() 한 줄).
"""

import argparse
import pathlib
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import MODELS, pick_device, save_brain

HERE = pathlib.Path(__file__).resolve().parent


def evaluate(model, loader, device):
    """시험 정확도: 학습 때 한 번도 안 본 사진 1만 장 중 몇 장을 맞히는지."""
    model.eval()
    correct = 0
    with torch.no_grad():                       # 시험 볼 때는 역전파가 필요 없어서 기울기 계산을 꺼요
        for x, y in loader:
            correct += (model(x.to(device)).argmax(1) == y.to(device)).sum().item()
    return correct / len(loader.dataset)


def main():
    ap = argparse.ArgumentParser(description="손글씨 숫자 학습")
    ap.add_argument("--model", choices=MODELS, default="cnn", help="cnn(기본) 또는 mlp")
    ap.add_argument("--epochs", type=int, default=3, help="학습 사진 6만 장을 몇 바퀴 볼지")
    ap.add_argument("--batch", type=int, default=64, help="한 번에 몇 장씩 보고 고칠지 (미니배치)")
    ap.add_argument("--lr", type=float, default=1e-3, help="학습률")
    ap.add_argument("--no-augment", action="store_true", help="사진을 살짝 돌리고 옮기는 연습(증강)을 끄기")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"계산 장치: {device}")

    # ---------------------------------------------------------------- 데이터
    # 학습용 사진은 매번 살짝 돌리고, 옮기고, 크기를 바꿔서 보여 줘요 (데이터 증강).
    # 그래야 마우스로 삐뚤게 그린 숫자도 잘 알아봐요. 시험용 사진은 그대로 써요.
    augment = [] if args.no_augment else [
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.85, 1.1))]
    data_dir = HERE / "data"
    train_set = datasets.MNIST(data_dir, train=True, download=True,
                               transform=transforms.Compose(augment + [transforms.ToTensor()]))
    test_set = datasets.MNIST(data_dir, train=False, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)
    print(f"학습 사진 {len(train_set):,}장, 시험 사진 {len(test_set):,}장")

    # ---------------------------------------------------------------- 뇌
    model = MODELS[args.model]().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"신경망: {args.model.upper()}, 가중치 {n_params:,}개")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)   # Adam: 경사하강법의 개량판
    loss_fn = nn.CrossEntropyLoss()                                # 10개 중 정답 숫자의 확률이 낮을수록 큰 오차

    print(f"학습 전 시험 정확도: {evaluate(model, test_loader, device) * 100:.1f}%  (아무렇게나 찍으면 10%)")

    brains = HERE / "brains"
    brains.mkdir(exist_ok=True)
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, running, seen = time.time(), 0.0, 0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            logits = model(x)                  # ① 순전파: 사진 64장에 대한 답
            loss = loss_fn(logits, y)          # ② 오차
            optimizer.zero_grad()              #    (지난번 기울기 지우기)
            loss.backward()                    # ③ 역전파: PyTorch가 자동으로 계산
            optimizer.step()                   # ④ 가중치 고치기
            running += loss.item()
            seen += len(x)
            if i % 200 == 0:
                print(f"  {epoch}바퀴째  {seen:>6,} / {len(train_set):,}장  오차 {running / 200:.3f}")
                running = 0.0
        acc = evaluate(model, test_loader, device)
        print(f"{epoch}바퀴 끝 ({time.time() - start:.0f}초)  시험 정확도 {acc * 100:.2f}%")
        if acc > best:
            best = acc
            save_brain(brains / f"{args.model}.pt", model, {
                "test_acc": acc, "epochs": epoch, "augment": not args.no_augment,
                "trained": time.strftime("%Y-%m-%d %H:%M"), "device": str(device)})

    print(f"\n다 배웠어요! 가장 좋았던 시험 정확도 {best * 100:.2f}% → {brains / (args.model + '.pt')}")
    print("이제 python app.py 로 숫자를 그려서 시험해 보세요.")


if __name__ == "__main__":
    main()
