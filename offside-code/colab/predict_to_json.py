"""Прогон обученного детектора и сохранение предсказаний в JSON для геометрического блока.

Координаты сохраняются в каноническом кадре 1280x720 (как использует homography.py).
sigma калибруется по valid: sigma_cal = sigma_scale * sigma_heatmap, где sigma_scale подбирается
так, чтобы медиана |ошибки| совпадала с теоретической для нормальной ошибки (1.1774 sigma).

  python predict_to_json.py --root /content/SoccerNet --ckpt .../best.pt --out .../preds.json

НЕ ЗАПУСКАЛОСЬ в среде разработки (нет PyTorch/GPU/данных). При ошибке пришлите её текст.
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch

from sn_common import CANON_H, CANON_W, KP_NAMES, N_KP, NAME2IDX, decode_heatmaps, load_split
from train_heatmap import IN_H, IN_W, MEAN, STD, STRIDE, Net


def run_split(model, items, dev, bs=16):
    res = []
    t_inf = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        ims = []
        for path, _, (W0, H0) in chunk:
            im = cv2.imread(path)[:, :, ::-1]
            im = cv2.resize(im, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            ims.append(((im - MEAN) / STD).transpose(2, 0, 1))
        x = torch.from_numpy(np.stack(ims)).to(dev)
        t0 = time.time()
        with torch.no_grad():
            pr = torch.sigmoid(model(x)).cpu().numpy()
        if dev == "cuda":
            torch.cuda.synchronize()
        t_inf.append((time.time() - t0) / len(chunk))
        for b, (path, gt, (W0, H0)) in enumerate(chunk):
            sx, sy = CANON_W / IN_W, CANON_H / IN_H          # вход сети -> канонический кадр
            pred = []
            for k, (x_, y_, conf, sg) in enumerate(decode_heatmaps(pr[b], STRIDE)):
                pred.append(dict(id=k, x=float(x_ * sx), y=float(y_ * sy), conf=float(conf),
                                 sigma_raw=float(sg * (sx + sy) / 2)))
            gts = {n: [u * CANON_W / W0, v * CANON_H / H0] for n, (u, v) in gt.items()}
            res.append(dict(file=path, gt=gts, pred=pred))
    return res, float(np.mean(t_inf[1:] or t_inf))


def calibrate_sigma(res, conf_thr=0.3):
    ratios = []
    for r in res:
        for p in r["pred"]:
            n = KP_NAMES[p["id"]]
            if p["conf"] > conf_thr and n in r["gt"]:
                e = np.hypot(p["x"] - r["gt"][n][0], p["y"] - r["gt"][n][1])
                ratios.append(e / max(p["sigma_raw"], 1e-3))
    return float(np.median(ratios) / 1.1774) if ratios else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["valid", "test"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net(pretrained=False).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location=dev))
    model.eval()
    out = dict(keypoint_names=KP_NAMES, canon=[CANON_W, CANON_H], splits={})
    for s in a.splits:
        items = load_split(a.root, s)
        res, t = run_split(model, items, dev)
        out["splits"][s] = res
        out.setdefault("net_ms_per_image", {})[s] = t * 1000
        print(s, len(res), "кадров, сеть:", round(t * 1000, 1), "мс/кадр")
    cal_from = "valid" if "valid" in out["splits"] else a.splits[0]
    out["sigma_scale"] = calibrate_sigma(out["splits"][cal_from])
    print("sigma_scale (калибровка по", cal_from + "):", out["sigma_scale"])
    for rs in out["splits"].values():
        for r in rs:
            for p in r["pred"]:
                p["sigma"] = p["sigma_raw"] * out["sigma_scale"]
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("сохранено:", a.out)


if __name__ == "__main__":
    main()
