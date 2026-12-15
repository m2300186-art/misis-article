"""Генератор синтетического бенчмарка вещательных кадров футбольного поля.

Для каждого кадра сохраняются: изображение, точная гомография поле->пиксель,
ключевые точки (видимость/окклюзия), положения игроков (мировые и пиксельные).
Эталон линии офсайда известен в метрах - на реальных данных его нет.

Запуск:  python3 synth_dataset.py --clips 100 --frames 30 --out data
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

import pitch_model as pm
from camera import IMG_H, IMG_W, NEAR, Camera, in_image, sample_clip_cameras

SPLITS = {"train": (0, 0.6), "val": (0.6, 0.8), "test": (0.8, 1.0)}
MIN_KP = 5


def split_of(clip, n_clips):
    r = clip / n_clips
    for s, (a, b) in SPLITS.items():
        if a <= r < b:
            return s
    return "test"


# ---------------------------------------------------------------- геометрия
def clip_poly_near(Xc):
    """Отсечение многоугольника в системе камеры плоскостью z = NEAR."""
    out = []
    n = len(Xc)
    for i in range(n):
        a, b = Xc[i], Xc[(i + 1) % n]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out) if out else np.zeros((0, 3))


def proj_cam(cam, Xc):
    return np.stack([cam.f * Xc[:, 0] / Xc[:, 2] + cam.cx,
                     cam.f * Xc[:, 1] / Xc[:, 2] + cam.cy], 1)


def densify(poly, step=0.4):
    out = [poly[0]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)


def local_scale(cam, xy):
    """Масштаб px/м в точке поля (корень из якобиана гомографии)."""
    H = cam.H
    p = H @ np.array([xy[0], xy[1], 1.0])
    if p[2] <= 1e-6:
        return 1.0
    J = np.array([[H[0, 0] * p[2] - p[0] * H[2, 0], H[0, 1] * p[2] - p[0] * H[2, 1]],
                  [H[1, 0] * p[2] - p[1] * H[2, 0], H[1, 1] * p[2] - p[1] * H[2, 1]]]) / p[2] ** 2
    return float(np.sqrt(abs(np.linalg.det(J))))


# ---------------------------------------------------------------- рендеринг
def make_stands(rng, base):
    small = rng.normal(0, 1, (36, 64, 3)) * 18
    img = cv2.resize(small.astype(np.float32), (IMG_W, IMG_H), interpolation=cv2.INTER_CUBIC)
    img += np.array(base, np.float32)
    dots = rng.random((IMG_H, IMG_W)) < 0.015
    img[dots] = rng.integers(0, 255, (dots.sum(), 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def render_frame(cam, players, style, rng, motion_px, motion_dir):
    img = style["stands"].copy()
    occ = np.zeros((IMG_H, IMG_W), np.uint8)
    # трава с полосами
    xs = np.linspace(-pm.HL - 6, pm.HL + 6, 22)
    for i in range(len(xs) - 1):
        quad = np.array([[xs[i], -pm.HW - 5], [xs[i + 1], -pm.HW - 5],
                         [xs[i + 1], pm.HW + 5], [xs[i], pm.HW + 5]])
        Xc = cam.to_cam(np.c_[quad, np.zeros(4)])
        Xc = clip_poly_near(Xc)
        if len(Xc) < 3:
            continue
        col = style["g1"] if i % 2 == 0 else style["g2"]
        cv2.fillPoly(img, [np.round(proj_cam(cam, Xc)).astype(np.int32)], col, cv2.LINE_AA)
    # линии разметки
    wcol = style["line"]
    for poly in pm.pitch_polylines():
        d = densify(poly)
        Xc = cam.to_cam(np.c_[d, np.zeros(len(d))])
        ok = Xc[:, 2] >= NEAR
        # разбиваем на непрерывные участки
        idx = np.where(ok)[0]
        if len(idx) < 2:
            continue
        splits = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        for run in splits:
            if len(run) < 2:
                continue
            uv = proj_cam(cam, Xc[run])
            mid = d[run[len(run) // 2]]
            th = max(1, int(round(0.12 * local_scale(cam, mid) * 1.3)))
            cv2.polylines(img, [np.round(uv * 8).astype(np.int32)], False, wcol,
                          th, cv2.LINE_AA, shift=3)
    for s in pm.pitch_spots():
        uv, z = cam.project_ground(s[None])
        if z[0] > NEAR:
            r = max(1, int(round(0.15 * local_scale(cam, s))))
            cv2.circle(img, tuple(np.round(uv[0]).astype(int)), r, wcol, -1, cv2.LINE_AA)
    # игроки
    rw = cam.R[0].copy(); rw[2] = 0; rw /= (np.linalg.norm(rw) + 1e-9)
    order = np.argsort([-cam.to_cam(np.array([[p["X"], p["Y"], 0.0]]))[0, 2] for p in players])
    for k in order:
        p = players[k]
        base = np.array([p["X"], p["Y"], 0.0])
        if cam.to_cam(base[None])[0, 2] < NEAR + 1:
            continue
        pts3 = [base - 0.22 * rw, base + 0.22 * rw,
                base + 0.30 * rw + [0, 0, 1.45], base - 0.30 * rw + [0, 0, 1.45]]
        uv, _ = cam.project(np.array(pts3))
        col = style["team"][p["team"]]
        cv2.fillConvexPoly(img, np.round(uv * 4).astype(np.int32), col, cv2.LINE_AA, shift=2)
        cv2.fillConvexPoly(occ, np.round(uv).astype(np.int32), 255)
        head, _ = cam.project((base + [0, 0, 1.68])[None])
        hr = max(1, int(round(0.11 * cam.f / cam.to_cam(base[None])[0, 2])))
        cv2.circle(img, tuple(np.round(head[0]).astype(int)), hr, (150, 170, 220), -1, cv2.LINE_AA)
        cv2.circle(occ, tuple(np.round(head[0]).astype(int)), hr, 255, -1)
    # графические плашки трансляции
    for (x0, y0, x1, y1, col) in style["banners"]:
        cv2.rectangle(img, (x0, y0), (x1, y1), col, -1)
        cv2.rectangle(occ, (x0, y0), (x1, y1), 255, -1)
    # постобработка: размытие движения, фокус, яркость, шум
    if motion_px > 1.5:
        k = int(min(motion_px * 0.6, 25)) | 1
        ker = np.zeros((k, k), np.float32)
        c = k // 2
        cv2.line(ker, (int(c - c * motion_dir[0]), int(c - c * motion_dir[1])),
                 (int(c + c * motion_dir[0]), int(c + c * motion_dir[1])), 1.0, 1)
        ker /= ker.sum() + 1e-9
        img = cv2.filter2D(img, -1, ker)
    img = cv2.GaussianBlur(img, (0, 0), style["blur"])
    img = img.astype(np.float32) * style["gain"] + style["bias"]
    img += rng.normal(0, style["noise"], img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), occ


# ---------------------------------------------------------------- клип
def make_clip(args):
    clip, n_frames, out, n_clips = args
    split = split_of(clip, n_clips)
    rng = np.random.default_rng(1000 + clip)
    while True:
        cams, info = sample_clip_cameras(rng, n_frames)
        nvis = [in_image(*(lambda r: (r[0], r[1]))(c.project_ground(pm.KP_WORLD))).sum() for c in cams]
        if min(nvis) >= MIN_KP:
            break
    style = dict(
        stands=make_stands(rng, rng.integers(60, 170, 3)),
        g1=tuple(int(v) for v in np.array([40, 120, 52]) * rng.uniform(0.8, 1.2, 3)),
        line=tuple(int(v) for v in rng.integers(215, 255, 3)),
        blur=rng.uniform(0.4, 1.3), gain=rng.uniform(0.85, 1.15), bias=rng.uniform(-12, 12),
        noise=rng.uniform(1.0, 4.0),
        team=[tuple(int(v) for v in rng.integers(30, 255, 3)) for _ in range(2)],
    )
    style["g2"] = tuple(int(v * 0.88) for v in style["g1"])
    banners = []
    if rng.random() < 0.7:
        banners.append((20, 20, int(rng.uniform(260, 420)), int(rng.uniform(55, 90)), (40, 30, 30)))
    if rng.random() < 0.5:
        banners.append((IMG_W - 130, 20, IMG_W - 20, 70, (200, 200, 200)))
    style["banners"] = banners
    # игроки (22 штуки + движение с постоянной скоростью)
    c0 = cams[len(cams) // 2]
    ctr = c0.R[2][:2] * 40 + c0.C[:2]
    ctr = np.clip(ctr, [-45, -25], [45, 25])
    pos = np.clip(rng.normal(ctr, [14, 9], (22, 2)), [-pm.HL + 1, -pm.HW + 1], [pm.HL - 1, pm.HW - 1])
    vel = rng.normal(0, 2.5, (22, 2))
    team = rng.integers(0, 2, 22)
    recs = []
    img_dir = os.path.join(out, "images", split)
    lab_dir = os.path.join(out, "labels", split)
    os.makedirs(img_dir, exist_ok=True); os.makedirs(lab_dir, exist_ok=True)
    for t, cam in enumerate(cams):
        xy = pos + vel * t / 25.0
        players = [dict(X=float(xy[i, 0]), Y=float(xy[i, 1]), team=int(team[i])) for i in range(22)]
        uvc, _ = cam.project_ground(np.array([[0.0, 0.0]]))
        tprev = cams[max(t - 1, 0)] if t > 0 else cams[1]
        mid = cam.R[2][:2] * 40 + cam.C[:2]
        m0, _ = cam.project_ground(mid[None]); m1, _ = tprev.project_ground(mid[None])
        dv = (m0 - m1)[0]
        mpx = float(np.hypot(*dv)); mdir = dv / (mpx + 1e-9) if mpx > 0 else np.array([1.0, 0.0])
        img, occ = render_frame(cam, players, style, rng, mpx, mdir)
        occ_d = cv2.dilate(occ, np.ones((5, 5), np.uint8))
        uv, z = cam.project_ground(pm.KP_WORLD)
        vis = in_image(uv, z)
        kps = []
        for k in range(pm.N_KP):
            o = False
            if vis[k]:
                o = bool(occ_d[int(uv[k, 1]), int(uv[k, 0])] > 0)
            kps.append(dict(id=k, x=float(uv[k, 0]), y=float(uv[k, 1]),
                            visible=bool(vis[k]), occluded=o))
        pl_out = []
        for i, p in enumerate(players):
            fuv, fz = cam.project_ground(np.array([[p["X"], p["Y"]]]))
            pl_out.append(dict(id=i, team=p["team"], X=p["X"], Y=p["Y"],
                               u=float(fuv[0, 0]), v=float(fuv[0, 1]),
                               visible=bool(in_image(fuv, fz)[0])))
        stem = f"clip{clip:03d}_f{t:02d}"
        cv2.imwrite(os.path.join(img_dir, stem + ".jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(75, 95))])
        # YOLO-pose: bbox = весь кадр
        line = ["0", "0.5", "0.5", "1", "1"]
        for k in kps:
            if k["visible"]:
                line += [f"{k['x'] / IMG_W:.6f}", f"{k['y'] / IMG_H:.6f}", "1" if k["occluded"] else "2"]
            else:
                line += ["0", "0", "0"]
        with open(os.path.join(lab_dir, stem + ".txt"), "w") as f:
            f.write(" ".join(line) + "\n")
        recs.append(dict(file=f"images/{split}/{stem}.jpg", split=split, clip=clip, frame=t,
                         camera_kind=info["kind"], f=cam.f, C=cam.C.tolist(), R=cam.R.tolist(),
                         H=cam.H.tolist(), n_visible=int(vis.sum()), keypoints=kps, players=pl_out))
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=100)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(c, a.frames, a.out, a.clips) for c in range(a.clips)]
    with Pool(a.workers) as p:
        res = p.map(make_clip, jobs, chunksize=1)
    recs = [r for rs in res for r in rs]
    with open(os.path.join(a.out, "annotations.json"), "w") as f:
        json.dump(dict(image_size=[IMG_W, IMG_H], keypoint_names=pm.KP_NAMES,
                       keypoint_world=pm.KP_WORLD.tolist(), frames=recs), f)
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"kpt_shape: [{pm.N_KP}, 3]\nnames:\n  0: pitch\n")
    print("кадров:", len(recs), {s: sum(r['split'] == s for r in recs) for s in SPLITS})
