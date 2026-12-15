"""Дообучение детектора людей (YOLO) на разметке SoccerNet-GSR и прогон на оценочных клипах.

Классы: 0 - игрок, 1 - вратарь, 2 - судья. Рамка обучается ровно как в разметке GSR (bbox_image), поэтому нижняя середина рамки
совпадает по определению с эталонной точкой опоры (bbox_pitch).
Обучающие клипы = все клипы сплита valid, КРОМЕ 20 оценочных (те же, что в gsr_predict.py / gsr_players.py: равномерная выборка).
Кадры обучения: каждый --train_stride-й кадр клипа (по умолчанию 10).

  pip install -q ultralytics
  python gsr_yolo.py --root /content/SoccerNet/gamestate-2024/valid --work /content/yolo --epochs 25
  (этапы по отдельности: --stage prepare | train | infer)

Результат: <work>/gsr_det_yolo.json (формат как gsr_det.json: foot, box, score, cls, col, hsv, hist) - для gsr_eval.py.
НЕ ЗАПУСКАЛОСЬ в среде разработки (нет GPU, ultralytics, данных): при ошибке пришлите текст целиком.
"""
import argparse
import glob
import json
import os
import shutil
import time

import cv2
import numpy as np

CANON_W, CANON_H = 1280, 720
CLS = {"player": 0, "goalkeeper": 1, "referee": 2}


def eval_clips(root, n=20):
    clips = sorted(d for d in glob.glob(os.path.join(root, "SNGS-*")) if os.path.isdir(d))
    return [clips[i] for i in np.linspace(0, len(clips) - 1, n).astype(int)], clips


def box_of(b):
    w, h = b["w"], b["h"]
    x0 = b["x"] if "x" in b else b["x_center"] - w / 2
    y0 = b["y"] if "y" in b else b["y_center"] - h / 2
    return x0, y0, w, h


def clip_frames(cd):
    js = json.load(open(os.path.join(cd, "Labels-GameState.json")))
    imgs = sorted(js["images"], key=lambda im: im["image_id"])
    cats = {c["id"]: c.get("name", str(c["id"])) for c in js["categories"]}
    per = {}
    for a in js["annotations"]:
        if a.get("bbox_image") is None:
            continue
        at = a.get("attributes") or {}
        role = at.get("role") or cats.get(a["category_id"], "?")
        if role in CLS:
            per.setdefault(a["image_id"], []).append((CLS[role], box_of(a["bbox_image"])))
    return imgs, per


def prepare(a):
    ev, allc = eval_clips(a.root, a.n_eval)
    ev = {os.path.basename(c) for c in ev}
    tr = [c for c in allc if os.path.basename(c) not in ev]
    val = tr[::12]                       # несколько обучающих клипов - для контроля обучения
    tr = [c for c in tr if c not in val]
    out = os.path.join(a.work, "data")
    for sp, cl in (("train", tr), ("val", val)):
        os.makedirs(f"{out}/images/{sp}", exist_ok=True); os.makedirs(f"{out}/labels/{sp}", exist_ok=True)
        n = 0
        for cd in cl:
            name = os.path.basename(cd)
            imgs, per = clip_frames(cd)
            for im in imgs[::a.train_stride]:
                src = os.path.join(cd, "img1", os.path.basename(im["file_name"]))
                if not os.path.exists(src):
                    continue
                W, H = im.get("width", 1920), im.get("height", 1080)
                stem = f"{name}_{im['image_id']}"
                shutil.copy(src, f"{out}/images/{sp}/{stem}.jpg")
                with open(f"{out}/labels/{sp}/{stem}.txt", "w") as f:
                    for c, (x0, y0, w, h) in per.get(im["image_id"], []):
                        x0, y0 = max(x0, 0), max(y0, 0)
                        w, h = min(w, W - x0), min(h, H - y0)
                        if w < 2 or h < 2:
                            continue
                        f.write(f"{c} {(x0 + w / 2) / W:.6f} {(y0 + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}\n")
                n += 1
        print(sp, "клипов", len(cl), "кадров", n)
    with open(f"{a.work}/data.yaml", "w") as f:
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: player\n  1: goalkeeper\n  2: referee\n")


def train(a):
    from ultralytics import YOLO
    m = YOLO(a.model)
    m.train(data=f"{a.work}/data.yaml", epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, project=a.work, name="run",
            exist_ok=True, workers=2, plots=False, patience=100, close_mosaic=3)


def color_feats(img_rgb, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = y1 - y0, x1 - x0
    roi = img_rgb[max(y0 + int(.15 * h), 0):y0 + int(.5 * h), x0 + int(.25 * w):x1 - int(.25 * w)]
    if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    grass = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] > 60)
    keep = ~grass
    if keep.sum() < 20:
        keep = np.ones(len(hsv), bool)
    hist = np.histogram(hsv[keep, 0], bins=12, range=(0, 180), weights=(hsv[keep, 1] > 40).astype(float))[0]
    hist = hist / max(hist.sum(), 1.0)
    return dict(col=np.median(lab[keep], 0).tolist(), hsv=hsv[keep].mean(0).tolist(), hist=hist.tolist())


def infer(a):
    from ultralytics import YOLO
    w = a.weights or f"{a.work}/run/weights/best.pt"
    m = YOLO(w)
    ev, _ = eval_clips(a.root, a.n_eval)
    out = dict(stride=a.stride, weights=w, clips={})
    tms = []
    for ci, cd in enumerate(ev):
        name = os.path.basename(cd)
        imgs, _ = clip_frames(cd)
        res = {}
        t0 = time.time()
        for im in imgs[:a.max_frames:a.stride]:
            path = os.path.join(cd, "img1", os.path.basename(im["file_name"]))
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            rgb = bgr[:, :, ::-1].copy()
            t1 = time.time()
            r = m.predict(rgb, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            tms.append(time.time() - t1)
            H, W = rgb.shape[:2]
            sx, sy = CANON_W / W, CANON_H / H
            dets = []
            for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                cf = color_feats(rgb, b)
                if cf is None:
                    continue
                dets.append(dict(foot=[float((b[0] + b[2]) / 2 * sx), float(b[3] * sy)],
                                 box=[float(b[0] * sx), float(b[1] * sy), float(b[2] * sx), float(b[3] * sy)],
                                 score=float(s), cls=int(c), **cf))
            res[str(im["image_id"])] = dets
        out["clips"][name] = res
        print(f"[{ci + 1}/{len(ev)}] {name}: {len(res)} кадров, {time.time() - t0:.0f} с", flush=True)
    out["ms_per_frame"] = float(np.mean(tms[1:] or tms) * 1000)
    print("YOLO, мс/кадр:", out["ms_per_frame"])
    p = f"{a.work}/gsr_det_yolo.json"
    json.dump(out, open(p, "w"), separators=(",", ":"))
    print("сохранено:", p, os.path.getsize(p) // 1024, "КБ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--work", default="/content/yolo")
    ap.add_argument("--stage", default="all", choices=["all", "prepare", "train", "infer"])
    ap.add_argument("--n_eval", type=int, default=20)
    ap.add_argument("--train_stride", type=int, default=10)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--max_frames", type=int, default=750)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--weights", default="")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    if a.stage in ("all", "prepare"):
        prepare(a)
    if a.stage in ("all", "train"):
        train(a)
    if a.stage in ("all", "infer"):
        infer(a)


if __name__ == "__main__":
    main()
