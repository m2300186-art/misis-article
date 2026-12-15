"""Обучение детектора ключевых точек поля (ResNet34-FPN, тепловые карты) на SoccerNet.

Запуск (Colab, GPU T4):
  python train_heatmap.py --root /content/SoccerNet --out /content/drive/MyDrive/offside/ckpt --epochs 30

Тепловые карты дают не только координаты, но и пространственный разброс (sigma),
который используется как оценка неопределённости ключевой точки.

НЕ ЗАПУСКАЛОСЬ в среде разработки (нет PyTorch/GPU/данных). При ошибке пришлите её текст.
"""
import argparse
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from sn_common import FLIP_IDX, N_KP, NAME2IDX, decode_heatmaps, load_split

IN_W, IN_H = 640, 352
STRIDE = 4
OUT_W, OUT_H = IN_W // STRIDE, IN_H // STRIDE
SIGMA_T = 2.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Net(nn.Module):
    def __init__(self, n_kp=N_KP, pretrained=True):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.lat1, self.lat2 = nn.Conv2d(64, 128, 1), nn.Conv2d(128, 128, 1)
        self.lat3, self.lat4 = nn.Conv2d(256, 128, 1), nn.Conv2d(512, 128, 1)
        self.smooth = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True))
        self.head = nn.Conv2d(128, n_kp, 1)

    def forward(self, x):
        c1 = self.l1(self.stem(x)); c2 = self.l2(c1); c3 = self.l3(c2); c4 = self.l4(c3)
        p = self.lat4(c4)
        p = F.interpolate(p, size=c3.shape[-2:], mode="bilinear", align_corners=False) + self.lat3(c3)
        p = F.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(c2)
        p = F.interpolate(p, size=c1.shape[-2:], mode="bilinear", align_corners=False) + self.lat1(c1)
        return self.head(self.smooth(p))


class DS(torch.utils.data.Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, kps, (W0, H0) = self.items[i]
        img = cv2.imread(path)[:, :, ::-1]
        pts = np.full((N_KP, 2), np.nan, np.float32)
        for n, (u, v) in kps.items():
            pts[NAME2IDX[n]] = (u, v)
        M = np.array([[IN_W / W0, 0, 0], [0, IN_H / H0, 0], [0, 0, 1]], np.float64)
        if self.train:
            ang = math.radians(random.uniform(-5, 5)); s = random.uniform(0.85, 1.15)
            tx, ty = random.uniform(-0.08, 0.08) * IN_W, random.uniform(-0.08, 0.08) * IN_H
            c, sn = s * math.cos(ang), s * math.sin(ang)
            cx, cy = IN_W / 2, IN_H / 2
            A = np.array([[c, -sn, cx - c * cx + sn * cy + tx],
                          [sn, c, cy - sn * cx - c * cy + ty], [0, 0, 1]])
            M = A @ M
        im = cv2.warpAffine(np.ascontiguousarray(img), M[:2], (IN_W, IN_H), flags=cv2.INTER_LINEAR)
        p = pts @ M[:2, :2].T + M[:2, 2]
        if self.train and random.random() < 0.5:
            im = im[:, ::-1]
            p[:, 0] = IN_W - 1 - p[:, 0]
            p = p[FLIP_IDX]
        im = im.astype(np.float32) / 255.0
        if self.train:
            im = im * random.uniform(0.75, 1.25) + random.uniform(-0.1, 0.1)
            im = im + np.random.normal(0, random.uniform(0, 0.03), im.shape).astype(np.float32)
            im = np.clip(im, 0, 1)
        im = (im - MEAN) / STD
        vis = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < IN_W) & (p[:, 1] >= 0) & (p[:, 1] < IN_H)
        yy, xx = np.mgrid[0:OUT_H, 0:OUT_W]
        tgt = np.zeros((N_KP, OUT_H, OUT_W), np.float32)
        for k in np.where(vis)[0]:
            gx, gy = p[k, 0] / STRIDE, p[k, 1] / STRIDE
            tgt[k] = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * SIGMA_T ** 2))
        return (torch.from_numpy(im.transpose(2, 0, 1).copy()), torch.from_numpy(tgt),
                torch.from_numpy(np.nan_to_num(p)), torch.from_numpy(vis))


def evaluate(model, loader, dev):
    model.eval()
    errs, loss_sum, n = [], 0.0, 0
    with torch.no_grad():
        for x, t, p, v in loader:
            x, t = x.to(dev), t.to(dev)
            pr = torch.sigmoid(model(x))
            loss_sum += float(((1 + 20 * t) * (pr - t) ** 2).mean()) * len(x); n += len(x)
            pr = pr.cpu().numpy()
            for b in range(len(x)):
                dec = decode_heatmaps(pr[b], STRIDE)
                for k in np.where(v[b].numpy())[0]:
                    if dec[k][2] > 0.3:
                        errs.append(np.hypot(dec[k][0] - p[b, k, 0].item(), dec[k][1] - p[b, k, 1].item()))
    return loss_sum / max(n, 1), (float(np.median(errs)) if errs else float("nan")), len(errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_train", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("устройство:", dev)
    tr = load_split(a.root, "train", max_n=a.max_train)
    va = load_split(a.root, "valid")
    print("train:", len(tr), "valid:", len(va))
    dl_tr = torch.utils.data.DataLoader(DS(tr, True), a.bs, shuffle=True, num_workers=2, drop_last=True)
    dl_va = torch.utils.data.DataLoader(DS(va, False), a.bs, shuffle=False, num_workers=2)
    model = Net().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=(dev == "cuda"))
    best = 1e9
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); run = 0.0
        for x, t, _, _ in dl_tr:
            x, t = x.to(dev), t.to(dev)
            with torch.autocast(device_type=dev, enabled=(dev == "cuda")):
                logits = model(x)
            pr = torch.sigmoid(logits.float())
            loss = ((1 + 20 * t) * (pr - t) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += float(loss)
        vl, med, cnt = evaluate(model, dl_va, dev)
        print(f"эпоха {ep + 1}/{a.epochs} train {run / len(dl_tr):.5f} val {vl:.5f} "
              f"медиана ошибки {med:.2f} px (вход {IN_W}x{IN_H}), точек {cnt}, {time.time() - t0:.0f} c", flush=True)
        if med < best:
            best = med
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
    print("лучшая медианная ошибка на valid, px:", best)


if __name__ == "__main__":
    main()
