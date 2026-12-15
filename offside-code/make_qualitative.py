"""Качественные примеры на РЕАЛЬНЫХ кадрах SoccerNet: ключевые точки, разметка из модели, линия офсайда с доверительной полосой.
  python3 make_qualitative.py --preds data/preds.json --img_root /content/SoccerNet --out figs_real --n 9
Положения «игроков» на рисунке - иллюстративные точки земли (детектор игроков в работе не используется)."""
import argparse, glob, json, os
from types import SimpleNamespace
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import homography as hg, pitch_model as pm, eval_real as er
from camera import IMG_W, IMG_H

def proj(theta, XY):
    p = hg.apply_Hn(theta, hg.norm_world(np.asarray(XY, float))) * hg.SI + [IMG_W / 2, IMG_H / 2]
    return p

def find_img(f, root):
    rel = f.split("SoccerNet/", 1)[-1]
    for c in (os.path.join(root, rel), f):
        if os.path.exists(c): return c
    g = glob.glob(os.path.join(root, "**", rel.split("calibration-2023/")[-1]), recursive=True)
    return g[0] if g else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/preds.json"); ap.add_argument("--img_root", default="/content/SoccerNet")
    ap.add_argument("--out", default="figs_real"); ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--real_json", default="results/real.json")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = json.load(open(a.preds)); R = json.load(open(a.real_json))
    cal, ch = R["calibrator"], R["chosen"]
    args = SimpleNamespace(min_gt=6, max_ref_sigma_m=0.30, max_ref_rms_px=3.0, ref_sigma=3.0)
    items, _ = er.build_items(d, "test", args)
    pick = [items[i] for i in np.linspace(0, len(items) - 1, a.n).astype(int)]
    polys = pm.pitch_polylines()
    cols = int(np.ceil(np.sqrt(a.n))); rows = int(np.ceil(a.n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(6.4 * cols, 3.6 * rows)); axs = np.atleast_1d(axs).ravel()
    rng = np.random.default_rng(1)
    for ax, it in zip(axs, pick):
        r = d["splits"]["test"][it["i"]]; path = find_img(r["file"], a.img_root)
        ax.axis("off")
        if path is None: ax.set_title("нет файла " + os.path.basename(r["file"])); continue
        img = cv2.cvtColor(cv2.resize(cv2.imread(path), (IMG_W, IMG_H)), cv2.COLOR_BGR2RGB); ax.imshow(img)
        mk = it["conf"] > er.CONF_THR; sg = er.sigma_cal(cal, it["sraw"], it["conf"])
        f = hg.fit_ua(it["ids"][mk], it["uv"][mk], sg[mk], sigma_sys=ch["sigma_sys"], tau2=ch["tau2"])
        if f is None: ax.set_title("модель не построена"); continue
        for P in polys:
            q = proj(f.theta, P); ok = (q[:, 0] > -200) & (q[:, 0] < IMG_W + 200) & (q[:, 1] > -200) & (q[:, 1] < IMG_H + 200)
            if ok.sum() > 1: ax.plot(q[ok, 0], q[ok, 1], color="#00e5ff", lw=1.2, alpha=.9)
        ax.scatter(*it["uv"][mk].T, s=26, facecolor="none", edgecolor="#ffd400", lw=1.4)
        gt = np.array(list(r["gt"].values())); ax.scatter(*gt.T, s=14, marker="x", color="#ff3b30", lw=1.2)
        # иллюстративная линия офсайда: точка земли в центре кадра, X = const, полоса ±2 sigma_X
        for _ in range(200):
            Xw = np.c_[rng.uniform(-pm.HL, pm.HL), rng.uniform(-pm.HW, pm.HW)]
            uvp = proj(f.theta, Xw)[0]
            if 0.25 * IMG_W < uvp[0] < 0.75 * IMG_W and 0.45 * IMG_H < uvp[1] < 0.9 * IMG_H: break
        X0, G = hg.x_and_grad(f.theta, uvp[None]); sX = float(np.sqrt(G[0] @ f.cov @ G[0]))
        Y = np.linspace(-pm.HW, pm.HW, 60)
        def ln(x): return proj(f.theta, np.c_[np.full_like(Y, x), Y])
        lo, hi, mid = ln(X0[0] - 2 * sX), ln(X0[0] + 2 * sX), ln(X0[0])
        ax.fill(np.r_[lo[:, 0], hi[::-1, 0]], np.r_[lo[:, 1], hi[::-1, 1]], color="#ff2d95", alpha=.35, lw=0)
        ax.plot(mid[:, 0], mid[:, 1], color="#ff2d95", lw=1.6)
        ax.scatter([uvp[0]], [uvp[1]], s=40, color="white", edgecolor="#ff2d95", zorder=5)
        ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0)
        ax.set_title(f"кадр {os.path.basename(path)}; точек: {int(mk.sum())}, σ линии (95%) = ±{2*sX*100:.0f} см", fontsize=9)
    for ax in axs[len(pick):]: ax.axis("off")
    plt.tight_layout(); out = os.path.join(a.out, "fig_real_examples.png"); plt.savefig(out, dpi=150); print("сохранено", out)

if __name__ == "__main__": main()
