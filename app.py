"""
app.py: 마우스로 숫자를 그리면, 학습한 신경망이 알아맞혀요.

    python app.py              # brains/cnn.pt를 불러와요 (없으면 mlp.pt)
    python app.py --brain mlp  # 보통 신경망(MLP) 뇌로 시험

먼저 python train.py 로 뇌를 학습시켜야 해요.

왼쪽  : 그림판, 그리고 신경망이 실제로 보는 28×28 그림
가운데: 신경망의 답 (숫자마다 확률)
오른쪽: 속 들여다보기 (CNN이면 1층 필터와, 각 필터가 내 그림에서 무늬를 찾은 곳)
아래  : 시험지 (학습 때 한 번도 안 본 사진). 누르면 왼쪽 그림판에 올려서 속을 들여다볼 수 있어요.
"""

import argparse
import pathlib
import tkinter as tk

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageTk

from model import load_brain

HERE = pathlib.Path(__file__).resolve().parent

KFONT, MONO = "Malgun Gothic", "Consolas"
BG, PANEL_BG = "#0f121b", "#171b28"
TEXT, DIM = "#e8ebf5", "#8a91a8"
BUTTON_BG = "#262b3d"
GOOD, BAD = "#5dd39e", "#ff6b6b"
BLUE = np.array([76, 159, 255], dtype=float)
ORANGE = np.array([255, 150, 60], dtype=float)
MID = np.array([28, 31, 44], dtype=float)

PAD = 280            # 그림판 크기 (MNIST 28×28의 10배)
PEN = 22             # 펜 굵기
TEST_COUNT = 10      # 시험지에 한 번에 보여 줄 사진 수


# ---------------------------------------------------------------------- 그림 → MNIST 모양
def to_mnist(ink):
    """
    그림판 그림을 MNIST 사진과 같은 모양으로 바꿔요.
    MNIST는 숫자를 20×20 상자에 맞게 줄이고, 무게중심이 28×28 한가운데 오도록 놓았어요.
    신경망은 그런 사진만 보고 배웠으니까, 내 그림도 똑같이 맞춰 줘야 잘 알아봐요.
    """
    arr = np.asarray(ink)
    ys, xs = np.nonzero(arr > 30)
    if len(xs) == 0:
        return None
    crop = ink.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = crop.size
    scale = 20 / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.asarray(crop.resize((nw, nh), Image.LANCZOS), dtype=np.float32) / 255
    total = small.sum()
    cy = (small.sum(axis=1) * np.arange(nh)).sum() / total     # 무게중심
    cx = (small.sum(axis=0) * np.arange(nw)).sum() / total
    top = int(np.clip(round(14 - cy), 0, 28 - nh))
    left = int(np.clip(round(14 - cx), 0, 28 - nw))
    out = np.zeros((28, 28), dtype=np.float32)
    out[top:top + nh, left:left + nw] = small
    return out


# ---------------------------------------------------------------------- 숫자 배열 → 화면 그림
def diverging(values):
    """-1(주황) ~ 0(어두움) ~ +1(파랑) 색칠. 가중치 그림용."""
    v = np.clip(values, -1, 1)[..., None]
    rgb = np.where(v > 0, MID + (BLUE - MID) * v, MID + (ORANGE - MID) * -v)
    return rgb.astype(np.uint8)


def heat(values):
    """0(어두움) → 파랑 → 흰색. 반응 세기 그림용."""
    t = np.clip(values, 0, 1)[..., None]
    low = MID + (BLUE - MID) * np.clip(t / 0.6, 0, 1)
    high = BLUE + (255 - BLUE) * np.clip((t - 0.6) / 0.4, 0, 1)
    return np.where(t < 0.6, low, high).astype(np.uint8)


def gray(values):
    v = (np.clip(values, 0, 1) * 255).astype(np.uint8)
    return np.stack([v, v, v], axis=-1)


def photo(rgb, size):
    """numpy 색 배열을 size 픽셀 크기의 tkinter 그림으로 (계단 모양 그대로 확대)."""
    return ImageTk.PhotoImage(Image.fromarray(rgb).resize((size, size), Image.NEAREST))


# ---------------------------------------------------------------------- 앱
class App:
    def __init__(self, root, model, info, brain_name):
        self.root, self.model, self.info = root, model, info
        root.title("손글씨 숫자 실험실")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.photos = {}                 # tkinter 그림은 참조를 들고 있어야 화면에서 안 사라져요
        self.predict_pending = False
        self.last = None                 # 마우스 직전 위치
        self.ink = Image.new("L", (PAD, PAD), 0)
        self.pen = ImageDraw.Draw(self.ink)
        self.test_x = self.test_y = None
        self.test_pred = None

        acc = info.get("test_acc", 0) * 100
        title = (f"뇌: {brain_name}  ·  시험 정확도 {acc:.2f}%  ·  {info.get('epochs', '?')}바퀴 학습"
                 f"  ·  {info.get('trained', '')}")
        tk.Label(root, text=title, font=(KFONT, 10), fg=DIM, bg=BG, anchor="w").grid(
            row=0, column=0, columnspan=3, sticky="we", padx=16, pady=(12, 0))

        self._build_pad()
        self._build_answer()
        self._build_inside()
        self._build_tests()
        root.bind("<Delete>", lambda e: self.clear())
        root.bind("<Escape>", lambda e: self.clear())
        self.clear()

    # ------------------------------------------------------------------ 화면 만들기
    def _section(self, column, title, hint):
        f = tk.Frame(self.root, bg=BG)
        f.grid(row=1, column=column, padx=(16 if column == 0 else 8, 16 if column == 2 else 8),
               pady=10, sticky="n")
        tk.Label(f, text=title, font=(KFONT, 11, "bold"), fg=TEXT, bg=BG, anchor="w").pack(fill="x")
        tk.Label(f, text=hint, font=(KFONT, 9), fg=DIM, bg=BG, anchor="w", justify="left").pack(
            fill="x", pady=(0, 6))
        return f

    def _button(self, parent, text, command):
        b = tk.Label(parent, text=text, font=(KFONT, 9), fg=TEXT, bg=BUTTON_BG, padx=10, pady=4, cursor="hand2")
        b.bind("<Button-1>", lambda e: command())
        return b

    def _build_pad(self):
        f = self._section(0, "숫자를 그려 보세요", "왼쪽 버튼으로 그리기\n오른쪽 버튼 또는 Delete로 지우기")
        self.pad = tk.Canvas(f, width=PAD, height=PAD, bg="#000000", highlightthickness=1,
                             highlightbackground="#2a2f42", cursor="pencil")
        self.pad.pack()
        self.pad.bind("<Button-1>", self.on_press)
        self.pad.bind("<B1-Motion>", self.on_drag)
        self.pad.bind("<ButtonRelease-1>", lambda e: setattr(self, "last", None))
        self.pad.bind("<Button-3>", lambda e: self.clear())
        self._button(f, "지우기", self.clear).pack(anchor="w", pady=(6, 0))

        row = tk.Frame(f, bg=BG)
        row.pack(fill="x", pady=(10, 0))
        self.preview = tk.Label(row, bg="#000000", width=84, height=84)
        self.preview.pack(side="left")
        tk.Label(row, text="신경망이 실제로 보는 그림\n28×28칸으로 줄이고\n무게중심을 가운데로 옮겼어요",
                 font=(KFONT, 9), fg=DIM, bg=BG, justify="left").pack(side="left", padx=10)

    def _build_answer(self):
        f = self._section(1, "신경망의 답", "숫자마다 '이 숫자일 확률'")
        top = tk.Frame(f, bg=BG)
        top.pack(fill="x")
        self.big = tk.Label(top, text="?", font=(MONO, 54, "bold"), fg=TEXT, bg=BG, width=2)
        self.big.pack(side="left")
        self.sure = tk.Label(top, font=(KFONT, 11), fg=DIM, bg=BG, justify="left")
        self.sure.pack(side="left", padx=8)
        self.bars = tk.Canvas(f, width=250, height=10 * 24, bg=BG, highlightthickness=0)
        self.bars.pack(pady=(4, 0))

    def _build_inside(self):
        kind = self.model.kind
        if kind == "cnn":
            hint = ("위 칸: 1층 필터 16개 (5×5). 파랑 칸에 잉크가 있으면 켜지고, 주황 칸에 있으면 꺼져요.\n"
                    "아래 칸: 그 필터가 내 그림을 훑으면서 무늬를 찾은 곳 (밝을수록 강하게)")
            title = "속 들여다보기: CNN 1층"
        else:
            hint = ("1층 뉴런 128개 중 지금 가장 세게 켜진 16개.\n"
                    "위 칸: 뉴런이 찾는 무늬 (784칸 가중치), 아래 숫자: 지금 반응 세기")
            title = "속 들여다보기: MLP 1층"
        f = self._section(2, title, hint)
        self.inside = tk.Canvas(f, width=8 * 60, height=2 * (40 + 64) + 8, bg=BG, highlightthickness=0)
        self.inside.pack()
        if kind == "cnn":
            filters = self.model.conv1.weight.detach()[:, 0].numpy()          # (16, 5, 5)
            scale = np.abs(filters).max()
            for k in range(16):
                x, y = self._cell(k)
                self.photos[f"filter{k}"] = photo(diverging(filters[k] / scale), 30)
                self.inside.create_image(x + 30, y + 18, image=self.photos[f"filter{k}"])
                self.inside.create_text(x + 6, y + 4, text=str(k + 1), anchor="nw", fill=DIM, font=(MONO, 8))
        self.map_items = []
        for k in range(16):
            x, y = self._cell(k)
            self.map_items.append(self.inside.create_image(x + 30, y + 40 + 30, anchor="center"))
            if kind == "mlp":
                self.inside.create_text(x + 30, y + 18, text="", fill=TEXT, font=(MONO, 9), tags=f"val{k}")

    @staticmethod
    def _cell(k):
        """16칸을 8칸씩 두 줄로."""
        return (k % 8) * 60, (k // 8) * (40 + 64 + 4)

    def _build_tests(self):
        f = tk.Frame(self.root, bg=PANEL_BG, padx=12, pady=10)
        f.grid(row=2, column=0, columnspan=3, sticky="we", padx=16, pady=(4, 14))
        head = tk.Frame(f, bg=PANEL_BG)
        head.pack(fill="x")
        tk.Label(head, text="시험지", font=(KFONT, 11, "bold"), fg=TEXT, bg=PANEL_BG).pack(side="left")
        self.test_hint = tk.Label(head, font=(KFONT, 9), fg=DIM, bg=PANEL_BG)
        self.test_hint.pack(side="left", padx=10)
        self._button(head, "틀린 문제만", lambda: self.new_tests(wrong_only=True)).pack(side="right")
        self._button(head, "다른 문제", self.new_tests).pack(side="right", padx=6)
        self.tests = tk.Canvas(f, width=TEST_COUNT * 104, height=84, bg=PANEL_BG, highlightthickness=0)
        self.tests.pack(anchor="w", pady=(8, 0))
        self.tests.bind("<Button-1>", self.on_test_click)
        try:
            from torchvision import datasets
            test_set = datasets.MNIST(HERE / "data", train=False, download=False)
            self.test_x, self.test_y = test_set.data.numpy(), test_set.targets.numpy()
            self.test_hint.config(text="학습 때 한 번도 안 본 사진이에요. 누르면 위 그림판에 올려서 속을 볼 수 있어요.")
            self.new_tests()
        except Exception:
            self.test_hint.config(text="data/ 폴더에 MNIST가 없어요. python train.py 를 먼저 실행하세요.")

    # ------------------------------------------------------------------ 그리기
    def on_press(self, event):
        self.last = (event.x, event.y)
        self.on_drag(event)

    def on_drag(self, event):
        x0, y0 = self.last or (event.x, event.y)
        x1, y1 = event.x, event.y
        self.pad.create_line(x0, y0, x1, y1, fill="#ffffff", width=PEN, capstyle="round", smooth=True, tags="ink")
        r = PEN / 2
        self.pen.line((x0, y0, x1, y1), fill=255, width=PEN)
        self.pen.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=255)    # 선 끝을 둥글게
        self.last = (x1, y1)
        if not self.predict_pending:                                     # 너무 자주 계산하지 않게 30ms마다
            self.predict_pending = True
            self.root.after(30, self.predict)

    def clear(self):
        self.pad.delete("all")
        self.ink.paste(0, (0, 0, PAD, PAD))
        self.show(None)

    # ------------------------------------------------------------------ 알아맞히기
    def predict(self):
        self.predict_pending = False
        self.show(to_mnist(self.ink))

    def show(self, img):
        """28×28 그림(0~1) 하나를 신경망에 넣고 결과를 전부 그려요. None이면 빈 화면."""
        self.photos["preview"] = photo(gray(img if img is not None else np.zeros((28, 28))), 84)
        self.preview.config(image=self.photos["preview"], width=84, height=84)
        if img is None:
            self.big.config(text="?")
            self.sure.config(text="숫자를 하나\n그려 보세요")
            self.draw_bars(np.zeros(10))
            for k, item in enumerate(self.map_items):
                self.inside.itemconfigure(item, image="")
                self.inside.itemconfigure(f"val{k}", text="")
            return
        keep = {}
        with torch.no_grad():
            logits = self.model(torch.from_numpy(img)[None, None], keep)
            probs = torch.softmax(logits, dim=1)[0].numpy()
        best = int(probs.argmax())
        self.big.config(text=str(best))
        self.sure.config(text=f"확신 {probs[best] * 100:.0f}%" +
                         ("" if probs[best] > 0.7 else "\n(헷갈려 해요)"))
        self.draw_bars(probs)
        self.draw_inside(keep["layer1"][0].numpy())

    def draw_bars(self, probs):
        c = self.bars
        c.delete("all")
        best = int(probs.argmax()) if probs.max() > 0 else -1
        for d in range(10):
            y = d * 24
            c.create_text(10, y + 11, text=str(d), fill=TEXT, font=(MONO, 12, "bold"))
            c.create_rectangle(26, y + 4, 196, y + 18, fill="#1d2130", outline="")
            if probs[d] > 0:
                c.create_rectangle(26, y + 4, 26 + 170 * probs[d], y + 18,
                                   fill="#4c9fff" if d == best else "#59607a", outline="")
            c.create_text(204, y + 11, text=f"{probs[d] * 100:.0f}%" if probs.max() > 0 else "",
                          anchor="w", fill=TEXT if d == best else DIM, font=(MONO, 9))

    def draw_inside(self, layer1):
        if self.model.kind == "cnn":
            maps = layer1                                          # (16, 28, 28): 필터마다 찾은 곳
            top = max(maps.max(), 1e-6)
            for k in range(16):
                self.photos[f"map{k}"] = photo(heat(maps[k] / top), 56)
                self.inside.itemconfigure(self.map_items[k], image=self.photos[f"map{k}"])
        else:
            weights = self.model.fc1.weight.detach().numpy()       # (128, 784)
            order = np.argsort(layer1)[::-1][:16]                  # 지금 가장 세게 켜진 뉴런 16개
            for k, n in enumerate(order):
                w = weights[n].reshape(28, 28)
                self.photos[f"map{k}"] = photo(diverging(w / np.abs(w).max()), 56)
                self.inside.itemconfigure(self.map_items[k], image=self.photos[f"map{k}"])
                self.inside.itemconfigure(f"val{k}", text=f"#{n} {layer1[n]:.1f}")

    # ------------------------------------------------------------------ 시험지
    def new_tests(self, wrong_only=False):
        if self.test_x is None:
            return
        rng = np.random.default_rng()
        if wrong_only:
            if self.test_pred is None:
                self.test_hint.config(text="시험 사진 1만 장을 전부 풀어 보는 중...")
                self.root.update()
                x = torch.from_numpy(self.test_x).float()[:, None] / 255
                with torch.no_grad():
                    self.test_pred = torch.cat([self.model(x[i:i + 1000]).argmax(1)
                                                for i in range(0, len(x), 1000)]).numpy()
            wrong = np.nonzero(self.test_pred != self.test_y)[0]
            self.test_hint.config(text=f"1만 장 중 {len(wrong)}장 틀렸어요. 사람이 봐도 헷갈리는 게 많아요.")
            self.shown = rng.choice(wrong, size=min(TEST_COUNT, len(wrong)), replace=False)
        else:
            self.shown = rng.choice(len(self.test_x), size=TEST_COUNT, replace=False)
        imgs = self.test_x[self.shown].astype(np.float32) / 255
        with torch.no_grad():
            preds = self.model(torch.from_numpy(imgs)[:, None]).argmax(1).numpy()
        c = self.tests
        c.delete("all")
        for k, (i, p) in enumerate(zip(self.shown, preds)):
            x = k * 104
            self.photos[f"test{k}"] = photo(gray(imgs[k]), 56)
            c.create_image(x + 28, 28, image=self.photos[f"test{k}"])
            ok = p == self.test_y[i]
            c.create_text(x + 64, 18, text=str(p), anchor="w", fill=GOOD if ok else BAD, font=(MONO, 16, "bold"))
            c.create_text(x + 64, 42, text="정답" if ok else f"정답 {self.test_y[i]}", anchor="w",
                          fill=GOOD if ok else BAD, font=(KFONT, 8))

    def on_test_click(self, event):
        k = event.x // 104
        if self.test_x is None or not (0 <= k < len(self.shown)):
            return
        img = self.test_x[self.shown[k]]
        self.pad.delete("all")
        self.ink.paste(Image.fromarray(img).resize((PAD, PAD), Image.BILINEAR))
        self.photos["pad"] = ImageTk.PhotoImage(self.ink)
        self.pad.create_image(0, 0, image=self.photos["pad"], anchor="nw", tags="ink")
        self.show(img.astype(np.float32) / 255)              # 시험 사진은 이미 MNIST 모양이라 그대로 넣어요


def main():
    ap = argparse.ArgumentParser(description="손글씨 숫자 실험실")
    ap.add_argument("--brain", default=None, help="cnn, mlp, 또는 뇌 파일(.pt) 경로")
    args = ap.parse_args()
    if args.brain and args.brain.endswith(".pt"):
        path = pathlib.Path(args.brain)
    else:
        names = [args.brain] if args.brain else ["cnn", "mlp"]
        path = next((HERE / "brains" / f"{n}.pt" for n in names if (HERE / "brains" / f"{n}.pt").exists()), None)
    if path is None or not path.exists():
        print("학습한 뇌 파일이 없어요. 먼저 python train.py 를 실행해 주세요.")
        return
    model, info = load_brain(path)
    root = tk.Tk()
    App(root, model, info, path.stem.upper())
    root.mainloop()


if __name__ == "__main__":
    main()
