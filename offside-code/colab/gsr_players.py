"""Детектор игроков на полном разрешении (1920x1080) + признаки цвета формы с маской травы.
Те же клипы, что в gsr_predict.py (равномерная выборка n_clips из valid), кадры с шагом --stride.
Координаты точки опоры - в каноническом кадре 1280x720 (как в gsr_preds.json).

  python gsr_players.py --root /content/SoccerNet/gamestate-2024/valid --out /content/pack/data/gsr_det.json --n_clips 20 --stride 10

Для каждого найденного человека: foot (нижняя лодыжка или низ рамки), box, score, kpt (плечи/бёдра: x, y, conf),
col - медиана Lab по пикселям туловища БЕЗ травы, hsv - среднее HSV без травы, hist - гистограмма цветового тона (12 корзин, без травы).
НЕ ЗАПУСКАЛОСЬ в среде разработки (нет GPU/данных): при ошибке пришлите текст целиком.
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
import torch
import torchvision

CANON_W, CANON_H = 1280, 720


def torso_roi(img, box, kp):
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = y1 - y0, x1 - x0
    idx = [5, 6, 11, 12]
    if all(kp[i][2] > 0.3 for i in idx):
        xs = [kp[i][0] for i in idx]; ys = [kp[i][1] for i in idx]
        xa, xb = min(xs), max(xs)
        ya, yb = min(kp[5][1], kp[6][1]), max(kp[11][1], kp[12][1])
        pad = 0.12 * (xb - xa)
        xa, xb = xa + pad, xb - pad
    else:
        xa, xb = x0 + 0.25 * w, x1 - 0.25 * w
        ya, yb = y0 + 0.15 * h, y0 + 0.5 * h
    xa, xb, ya, yb = int(max(xa, 0)), int(xb), int(max(ya, 0)), int(yb)
    return img[ya:yb, xa:xb] if (xb - xa) > 2 and (yb - ya) > 2 else None


def color_feats(roi):
    if roi is None or roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    grass = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 60)
    keep = ~grass
    if keep.sum() < 20:
        keep = np.ones(len(hsv), bool)
    hist = np.histogram(hsv[keep, 0], bins=12, range=(0, 180), weights=(hsv[keep, 1] > 40).astype(float))[0]
    hist = hist / max(hist.sum(), 1.0)
    return dict(col=np.median(lab[keep], 0).tolist(), hsv=hsv[keep].mean(0).tolist(), hist=hist.tolist(),
                grass_frac=float(grass.mean()))


def detect(M, img_rgb, dev, score=0.5):
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).to(dev)
    with torch.no_grad():
        o = M([t])[0]
    sx, sy = CANON_W / img_rgb.shape[1], CANON_H / img_rgb.shape[0]
    out = []
    for b, s, k in zip(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["keypoints"].cpu().numpy()):
        if s < score:
            continue
        ank = [p for p in (k[15], k[16]) if p[2] > 0.5]
        foot = max(ank, key=lambda p: p[1])[:2] if ank else np.array([(b[0] + b[2]) / 2, b[3]])
        cf = color_feats(torso_roi(img_rgb, b, k))
        if cf is None:
            continue
        out.append(dict(foot=[float(foot[0] * sx), float(foot[1] * sy)], box=[float(b[0] * sx), float(b[1] * sy), float(b[2] * sx), float(b[3] * sy)],
                        score=float(s), kpt=[[float(k[i][0] * sx), float(k[i][1] * sy), float(k[i][2])] for i in (5, 6, 11, 12, 15, 16)], **cf))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_clips", type=int, default=20)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=750)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").to(dev).eval()
    clips = sorted(d for d in glob.glob(os.path.join(a.root, "SNGS-*")) if os.path.isdir(d))
    if a.n_clips < len(clips):
        clips = [clips[i] for i in np.linspace(0, len(clips) - 1, a.n_clips).astype(int)]
    out, tm = dict(stride=a.stride, clips={}), []
    for ci, cd in enumerate(clips):
        name = os.path.basename(cd)
        js = json.load(open(os.path.join(cd, "Labels-GameState.json")))
        imgs = sorted(js["images"], key=lambda im: im["image_id"])[:a.max_frames:a.stride]
        res = {}
        t0 = time.time()
        for im in imgs:
            path = os.path.join(cd, "img1", os.path.basename(im["file_name"]))
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            rgb = bgr[:, :, ::-1].copy()
            t1 = time.time()
            res[str(im["image_id"])] = detect(M, rgb, dev)
            tm.append(time.time() - t1)
        out["clips"][name] = res
        print(f"[{ci + 1}/{len(clips)}] {name}: {len(res)} кадров, {time.time() - t0:.0f} с", flush=True)
    out["ms_per_frame"] = float(np.mean(tm[1:] or tm) * 1000)
    print("детектор игроков (полное разрешение), мс/кадр:", out["ms_per_frame"])
    json.dump(out, open(a.out, "w"), separators=(",", ":"))
    print("сохранено:", a.out, os.path.getsize(a.out) // 1024, "КБ")


if __name__ == "__main__":
    main()
