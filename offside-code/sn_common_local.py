"""Общие функции для SoccerNet Camera Calibration (формат 2023).

В разметке SoccerNet нет готовых ключевых точек, только ломаные линий разметки
(нормированные координаты x,y в [0,1]). Ключевые точки строятся как пересечения
подогнанных прямых (так делали победители челленджа). Используются 22
пересечения прямых линий; они соответствуют точкам pitch_model.KP_NAMES.

НЕ ЗАПУСКАЛОСЬ в среде разработки (там нет данных SoccerNet и PyTorch): при ошибке
пришлите текст ошибки целиком.
"""
import glob
import json
import os

import numpy as np

CANON_W, CANON_H = 1280, 720

# (имя точки, линия A, линия B). Имена совпадают с pitch_model.KP_NAMES.
# top = дальняя сторона (+Y), bottom = ближняя (-Y); left/right - как в кадре.
KP_DEF = [
    ("corner_LF", "Side line left", "Side line top"),
    ("corner_LN", "Side line left", "Side line bottom"),
    ("corner_RF", "Side line right", "Side line top"),
    ("corner_RN", "Side line right", "Side line bottom"),
    ("halfway_F", "Middle line", "Side line top"),
    ("halfway_N", "Middle line", "Side line bottom"),
]
for _s, _T in (("L", "left"), ("R", "right")):
    KP_DEF += [
        (f"pen_corner_{_s}F", f"Big rect. {_T} main", f"Big rect. {_T} top"),
        (f"pen_corner_{_s}N", f"Big rect. {_T} main", f"Big rect. {_T} bottom"),
        (f"pen_goalline_{_s}F", f"Big rect. {_T} top", f"Side line {_T}"),
        (f"pen_goalline_{_s}N", f"Big rect. {_T} bottom", f"Side line {_T}"),
        (f"ga_corner_{_s}F", f"Small rect. {_T} main", f"Small rect. {_T} top"),
        (f"ga_corner_{_s}N", f"Small rect. {_T} main", f"Small rect. {_T} bottom"),
        (f"ga_goalline_{_s}F", f"Small rect. {_T} top", f"Side line {_T}"),
        (f"ga_goalline_{_s}N", f"Small rect. {_T} bottom", f"Side line {_T}"),
    ]
KP_NAMES = [d[0] for d in KP_DEF]
N_KP = len(KP_NAMES)          # 22
NAME2IDX = {n: i for i, n in enumerate(KP_NAMES)}


def _flip_name(n):
    head, last = n.rsplit("_", 1)
    if last[0] == "L":
        last = "R" + last[1:]
    elif last[0] == "R":
        last = "L" + last[1:]
    return head + "_" + last


FLIP_IDX = np.array([NAME2IDX[_flip_name(n)] for n in KP_NAMES])


def _fit_line(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c)
    d = Vt[0]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ c])


def _parse_lines(js, W, H):
    out = {}
    for name, pts in js.items():
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        try:
            P = np.array([[p["x"] * W, p["y"] * H] for p in pts], float)
        except (TypeError, KeyError):
            continue
        out[name] = P
    return out


def keypoints_from_lines(js, W, H, tol_frac=0.12):
    """json аннотации -> {имя точки: (u, v)} в пикселях исходного кадра."""
    lines = _parse_lines(js, W, H)
    res = {}
    for name, a, b in KP_DEF:
        if a not in lines or b not in lines:
            continue
        Pa, Pb = lines[a], lines[b]
        if np.ptp(Pa, 0).max() < 20 or np.ptp(Pb, 0).max() < 20:
            continue
        la, lb = _fit_line(Pa), _fit_line(Pb)
        if abs(la[0] * lb[1] - la[1] * lb[0]) < 0.1:      # почти параллельны
            continue
        x = np.cross(la, lb)
        if abs(x[2]) < 1e-9:
            continue
        u, v = x[0] / x[2], x[1] / x[2]
        if not (0 <= u < W and 0 <= v < H):
            continue
        tol = tol_frac * W
        if (np.hypot(*(Pa - [u, v]).T).min() > tol) or (np.hypot(*(Pb - [u, v]).T).min() > tol):
            continue
        res[name] = (float(u), float(v))
    return res


def find_split_dir(root, split):
    cands = [d for d in glob.glob(os.path.join(root, "**", split), recursive=True) if os.path.isdir(d)]
    cands = [d for d in cands if glob.glob(os.path.join(d, "*.jpg"))]
    if not cands:
        raise FileNotFoundError(f"Не найдена папка '{split}' с jpg внутри {root}")
    return cands[0]


def load_split(root, split, min_kp=4, max_n=None):
    """Список (путь_к_jpg, {имя: (u,v)}, (W,H))."""
    import cv2
    d = find_split_dir(root, split)
    items = []
    for jpg in sorted(glob.glob(os.path.join(d, "*.jpg"))):
        js_path = jpg[:-4] + ".json"
        if not os.path.exists(js_path):
            continue
        with open(js_path) as f:
            js = json.load(f)
        if not isinstance(js, dict):
            continue
        im = cv2.imread(jpg)
        if im is None:
            continue
        H, W = im.shape[:2]
        kps = keypoints_from_lines(js, W, H)
        if len(kps) >= min_kp:
            items.append((jpg, kps, (W, H)))
        if max_n and len(items) >= max_n:
            break
    return items


def decode_heatmaps(hm, stride=4, win=4, rel_floor=0.2):
    """hm (N,h,w) вероятности -> список (x, y, conf, sigma) в пикселях входа сети.
    sigma - изотропное СКО по пространственному разбросу тепловой карты вокруг пика."""
    N, h, w = hm.shape
    out = []
    for k in range(N):
        m = hm[k]
        y0, x0 = np.unravel_index(np.argmax(m), m.shape)
        peak = float(m[y0, x0])
        ya, yb = max(y0 - win, 0), min(y0 + win + 1, h)
        xa, xb = max(x0 - win, 0), min(x0 + win + 1, w)
        sub = np.clip(m[ya:yb, xa:xb] - rel_floor * peak, 0, None)
        s = sub.sum()
        if s <= 1e-9:
            out.append((x0 * stride, y0 * stride, peak, 1.0 * stride))
            continue
        yy, xx = np.mgrid[ya:yb, xa:xb]
        cx, cy = (sub * xx).sum() / s, (sub * yy).sum() / s
        vx = (sub * (xx - cx) ** 2).sum() / s + 1 / 12
        vy = (sub * (yy - cy) ** 2).sum() / s + 1 / 12
        out.append((cx * stride, cy * stride, peak, float(np.sqrt(0.5 * (vx + vy)) * stride)))
    return out
