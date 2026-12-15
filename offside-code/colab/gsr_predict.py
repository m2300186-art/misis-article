"""SoccerNet-GSR (gamestate-2024): прогон детектора ключевых точек по видеоклипам + разметка игроков.

Для каждого клипа сохраняется по кадрам:
  pred    - 22 ключевые точки (канонический кадр 1280x720: x, y, conf, sigma_raw);
  players - РАЗМЕТКА игроков: роль, команда, точка опоры в пикселях (канонич. кадр) и метры поля
            (bbox_pitch, которые дал разметчик) - это эталон положения игрока на поле;
  det     - (опционально, раз в --pl_stride кадров) игроки, найденные Keypoint R-CNN:
            точка опоры (нижняя лодыжка), цвет формы (Lab).

  python gsr_predict.py --root /content/SoccerNet/gamestate-2024/valid --ckpt /content/ckpt/best.pt \
        --out /content/gsr_preds.json --n_clips 20 --stride 1 --pl_stride 25

Запускать из папки, где лежат sn_common.py и train_heatmap.py.
НЕ ЗАПУСКАЛОСЬ в среде разработки (нет GPU/данных): при ошибке пришлите текст целиком.
"""
import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from sn_common import CANON_H, CANON_W, KP_NAMES, decode_heatmaps
from train_heatmap import IN_H, IN_W, MEAN, STD, STRIDE, Net


def foot_from_bbox(b):
    """bbox_image GSR: x,y - левый верхний угол (+ x_center,y_center, w, h)."""
    w, h = b["w"], b["h"]
    if "x_center" in b:
        xc = b["x_center"]
    else:
        xc = b["x"] + w / 2
    top = b["y"] if "y" in b else b["y_center"] - h / 2
    return xc, top + h


def load_clip(clip_dir):
    js = json.load(open(os.path.join(clip_dir, "Labels-GameState.json")))
    imgs = {im["image_id"]: im for im in js["images"]}
    cats = {c["id"]: c.get("name", str(c["id"])) for c in js["categories"]}
    per = {}
    for a in js["annotations"]:
        if a.get("bbox_pitch") is None or a.get("bbox_image") is None:
            continue
        at = a.get("attributes") or {}
        role = at.get("role") or cats.get(a["category_id"], "?")
        if role not in ("player", "goalkeeper", "referee", "other"):
            continue
        per.setdefault(a["image_id"], []).append(dict(role=role, team=at.get("team"), a=a))
    frames = []
    for iid in sorted(imgs):
        im = imgs[iid]
        path = os.path.join(clip_dir, "img1", os.path.basename(im["file_name"]))
        if not os.path.exists(path):
            g = glob.glob(os.path.join(clip_dir, "**", os.path.basename(im["file_name"])), recursive=True)
            if not g:
                continue
            path = g[0]
        frames.append((iid, path, im.get("width", 1920), im.get("height", 1080), per.get(iid, [])))
    return frames


def read_img(path):
    return cv2.imread(path)


def jersey_color(img, b):
    x0, y0, x1, y1 = [int(v) for v in b]
    h, w = y1 - y0, x1 - x0
    roi = img[max(y0 + int(.15 * h), 0):y0 + int(.5 * h), x0 + int(.25 * w):x1 - int(.25 * w)]
    if roi.size == 0:
        return [0.0, 0.0, 0.0]
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    return np.median(lab, 0).tolist()


def detect_players(M, img_rgb, dev, score=0.7):
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).to(dev)
    with torch.no_grad():
        o = M([t])[0]
    out = []
    for b, s, k in zip(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["keypoints"].cpu().numpy()):
        if s < score:
            continue
        ank = [p for p in (k[15], k[16]) if p[2] > 0.5]
        foot = max(ank, key=lambda p: p[1])[:2] if ank else np.array([(b[0] + b[2]) / 2, b[3]])
        out.append(dict(foot=[float(foot[0]), float(foot[1])], box=[float(v) for v in b],
                        jersey=jersey_color(img_rgb, b)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="папка split (valid), внутри SNGS-xxx")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_clips", type=int, default=20)
    ap.add_argument("--stride", type=int, default=1, help="шаг по кадрам для детектора ключевых точек")
    ap.add_argument("--max_frames", type=int, default=750)
    ap.add_argument("--pl_stride", type=int, default=25, help="шаг детектора игроков (0 - не запускать)")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("устройство:", dev)
    model = Net(pretrained=False).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    model.eval()
    PM = None
    if a.pl_stride > 0:
        import torchvision
        PM = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").to(dev).eval()

    clips = sorted(d for d in glob.glob(os.path.join(a.root, "SNGS-*")) if os.path.isdir(d))
    # равномерно по списку клипов (а не первые N)
    if a.n_clips < len(clips):
        clips = [clips[i] for i in np.linspace(0, len(clips) - 1, a.n_clips).astype(int)]
    print("клипов:", len(clips))
    out = dict(keypoint_names=KP_NAMES, canon=[CANON_W, CANON_H], stride=a.stride, clips={}, net_ms=None)
    t_net, t_pl = [], []
    pool = ThreadPoolExecutor(4)
    for ci, cd in enumerate(clips):
        name = os.path.basename(cd)
        fr = load_clip(cd)[:a.max_frames:a.stride]
        recs = []
        t0 = time.time()
        for i in range(0, len(fr), a.bs):
            chunk = fr[i:i + a.bs]
            raws = list(pool.map(read_img, [c[1] for c in chunk]))
            ims = []
            for im in raws:
                z = cv2.resize(im[:, :, ::-1], (IN_W, IN_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                ims.append(((z - MEAN) / STD).transpose(2, 0, 1))
            x = torch.from_numpy(np.stack(ims)).to(dev)
            t1 = time.time()
            with torch.no_grad():
                pr = torch.sigmoid(model(x)).cpu().numpy()
            if dev == "cuda":
                torch.cuda.synchronize()
            t_net.append((time.time() - t1) / len(chunk))
            for b, (iid, path, W0, H0, anns) in enumerate(chunk):
                sx, sy = CANON_W / IN_W, CANON_H / IN_H
                pred = [dict(id=k, x=float(x_ * sx), y=float(y_ * sy), conf=float(c_),
                             sigma_raw=float(sg * (sx + sy) / 2))
                        for k, (x_, y_, c_, sg) in enumerate(decode_heatmaps(pr[b], STRIDE))]
                pls = []
                for p in anns:
                    u, v = foot_from_bbox(p["a"]["bbox_image"])
                    bp = p["a"]["bbox_pitch"]
                    pls.append(dict(role=p["role"], team=p["team"], u=u * CANON_W / W0, v=v * CANON_H / H0,
                                    X=bp["x_bottom_middle"], Y=bp["y_bottom_middle"]))
                rec = dict(f=int(iid), pred=pred, players=pls)
                if PM is not None and (i + b) * a.stride % a.pl_stride == 0:
                    rgb = cv2.resize(raws[b], (CANON_W, CANON_H))[:, :, ::-1].copy()
                    t2 = time.time()
                    rec["det"] = detect_players(PM, rgb, dev)
                    t_pl.append(time.time() - t2)
                recs.append(rec)
        out["clips"][name] = recs
        print(f"[{ci + 1}/{len(clips)}] {name}: {len(recs)} кадров, {time.time() - t0:.0f} с", flush=True)
    out["net_ms"] = float(np.mean(t_net[1:] or t_net) * 1000)
    out["players_ms"] = float(np.mean(t_pl[1:] or t_pl) * 1000) if t_pl else None
    print("сеть, мс/кадр:", out["net_ms"], " детектор игроков, мс/кадр:", out["players_ms"])
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("сохранено:", a.out, os.path.getsize(a.out) // 1024, "КБ")


if __name__ == "__main__":
    main()
