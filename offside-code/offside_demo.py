"""Линия офсайда на РЕАЛЬНЫХ кадрах: игроки -> команды -> предпоследний защитник -> линия, зазор, вердикт или отказ.
Детектор игроков: torchvision Keypoint R-CNN (COCO, точки лодыжек). Геометрия и неопределённость - UA-Offside.
  python3 offside_demo.py --preds data/preds.json --real results/real.json --img_root /content/SoccerNet --out figs_real --n 6
ВАЖНО: показ иллюстративный - момент передачи на кадре неизвестен, мяч не учитывается, команды определяются по цвету формы
эвристически, точка опоры - нижняя из двух лодыжек. Точность вердиктов на реальных кадрах не оценивается (разметки офсайда нет)."""
import argparse, glob, json, os
from math import erf, sqrt
from types import SimpleNamespace
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import homography as hg, pitch_model as pm, eval_real as er
from camera import IMG_W, IMG_H

Z_ABSTAIN = 1.0           # |Δ|/σ_Δ ниже порога -> отказ (≈ 68% двусторонний уровень)


def Phi(x): return 0.5 * (1 + erf(x / sqrt(2)))


def detect_players(img_rgb, device="cpu", score=0.7):
    """-> список dict(box, foot(u,v), jersey(L,a,b)); лодыжки COCO: 15 левая, 16 правая."""
    import torch, torchvision
    global _M
    if "_M" not in globals():
        _M = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").to(device).eval()
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255).to(device)
    with torch.no_grad():
        o = _M([t])[0]
    out = []
    for b, s, k in zip(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["keypoints"].cpu().numpy()):
        if s < score: continue
        la, ra = k[15], k[16]
        ank = [p for p in (la, ra) if p[2] > 0.5]
        foot = max(ank, key=lambda p: p[1])[:2] if ank else np.array([(b[0] + b[2]) / 2, b[3]])
        out.append(dict(box=b, foot=np.asarray(foot, float), jersey=jersey_color(img_rgb, b, k)))
    return out


def jersey_color(img, b, k):
    x0, y0, x1, y1 = [int(v) for v in b]; h = y1 - y0; w = x1 - x0
    roi = img[max(y0 + int(.15 * h), 0):y0 + int(.5 * h), x0 + int(.25 * w):x1 - int(.25 * w)]
    if roi.size == 0: return np.zeros(3)
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    return np.median(lab, 0)


def assign_teams(pl):
    """k-means (k=2) по цвету формы; возвращает метки 0/1."""
    C = np.array([p["jersey"] for p in pl], np.float32)
    if len(C) < 4: return None
    _, lab, _ = cv2.kmeans(C, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3), 5, cv2.KMEANS_PP_CENTERS)
    return lab.ravel()


def offside_scene(theta, cov, pl):
    """Возвращает dict или None. X - координата вдоль поля; ворота, которые атакуют, - ближайшие к центру масс игроков."""
    foot = np.array([p["foot"] for p in pl])
    XY = hg.world_x_from_pixel(theta, foot)
    X = XY[:, 0]
    ok = (np.abs(XY[:, 0]) <= pm.HL + 0.5) & (np.abs(XY[:, 1]) <= pm.HW + 0.5)   # только игроки внутри разметки поля
    if ok.sum() < 5: return None
    pl = [p for p, o in zip(pl, ok) if o]; foot, X = foot[ok], X[ok]
    team = assign_teams(pl)
    if team is None: return None
    goal = np.sign(np.median(X)) or 1.0                 # атакуемые ворота: сторона, где сосредоточены игроки
    d = goal * X                                         # «глубина» в сторону ворот
    deff = int(team[np.argmax(d)])                       # защищается команда с игроком, ближайшим к воротам (вратарь)
    D = np.where(team == deff)[0]; A = np.where(team != deff)[0]
    if len(D) < 2 or len(A) < 1: return None
    D = D[np.argsort(-d[D])]; d2 = D[1]                  # предпоследний защитник (второй от ворот)
    a = A[np.argmax(d[A])]                               # дальше всех вперёд из нападающих
    gap, sg, Xa, sa = hg.offside_gap(theta, cov, foot[a][None], foot[d2][None])
    gap = float(goal * gap[0]); sg = float(sg[0]); z = abs(gap) / max(sg, 1e-9)
    verdict = "ОТКАЗ" if z < Z_ABSTAIN else ("ОФСАЙД" if gap > 0 else "НЕ ОФСАЙД")
    return dict(goal=goal, d2=d2, a=a, foot=foot, team=team, gap=gap, sig=sg, z=z, verdict=verdict,
                p_off=Phi(gap / max(sg, 1e-9)), X_line=float(X[d2]), n=len(pl))


def proj(theta, XY):
    return hg.apply_Hn(theta, hg.norm_world(np.asarray(XY, float))) * hg.SI + [IMG_W / 2, IMG_H / 2]


def find_img(f, root):
    rel = f.split("SoccerNet/", 1)[-1]
    for c in (os.path.join(root, rel), f):
        if os.path.exists(c): return c
    g = glob.glob(os.path.join(root, "**", rel.split("calibration-2023/")[-1]), recursive=True)
    return g[0] if g else None


def draw(ax, img, theta, cov, sc, pl, title):
    ax.imshow(img); ax.axis("off")
    for P in pm.pitch_polylines():
        q = proj(theta, P); ok = (q[:, 0] > -200) & (q[:, 0] < IMG_W + 200) & (q[:, 1] > -200) & (q[:, 1] < IMG_H + 200)
        if ok.sum() > 1: ax.plot(q[ok, 0], q[ok, 1], color="#00e5ff", lw=.8, alpha=.5)
    if sc is None:
        ax.set_title(title + " – сцена не построена", fontsize=9); return
    col = np.array(["#4da3ff", "#ffb020"])
    for i, p in enumerate(pl if len(pl) == len(sc["team"]) else []):
        pass
    Y = np.linspace(-pm.HW, pm.HW, 60)
    _, G = hg.x_and_grad(theta, sc["foot"][sc["d2"]][None]); sX = float(np.sqrt(G[0] @ cov @ G[0]))
    for x, lw, a in ((sc["X_line"] - 2 * sX, 0, .0), (sc["X_line"] + 2 * sX, 0, .0)): pass
    lo, hi, mid = (proj(theta, np.c_[np.full_like(Y, sc["X_line"] + s * 2 * sX), Y]) for s in (-1, 1, 0))
    ax.fill(np.r_[lo[:, 0], hi[::-1, 0]], np.r_[lo[:, 1], hi[::-1, 1]], color="#ff2d95", alpha=.3, lw=0)
    ax.plot(mid[:, 0], mid[:, 1], color="#ff2d95", lw=1.8)
    for i, f in enumerate(sc["foot"]):
        ax.scatter(*f, s=22, color=col[int(sc["team"][i])], edgecolor="k", lw=.5, zorder=4)
    ax.scatter(*sc["foot"][sc["d2"]], s=90, facecolor="none", edgecolor="#ff2d95", lw=2, zorder=5)
    ax.scatter(*sc["foot"][sc["a"]], s=90, marker="s", facecolor="none", edgecolor="white", lw=2, zorder=5)
    c = {"ОФСАЙД": "#ff3b30", "НЕ ОФСАЙД": "#34c759", "ОТКАЗ": "#ffd400"}[sc["verdict"]]
    ax.text(12, IMG_H - 14, f"{sc['verdict']}  Δ = {sc['gap'] * 100:+.0f} ± {sc['sig'] * 100:.0f} см, z = {sc['z']:.1f}",
            color="black", fontsize=9, bbox=dict(facecolor=c, alpha=.9, pad=2, lw=0), va="bottom")
    ax.set_xlim(0, IMG_W); ax.set_ylim(IMG_H, 0); ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/preds.json"); ap.add_argument("--real", default="results/real.json")
    ap.add_argument("--img_root", default="/content/SoccerNet"); ap.add_argument("--out", default="figs_real")
    ap.add_argument("--n", type=int, default=6); ap.add_argument("--scan", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d = json.load(open(a.preds)); R = json.load(open(a.real)); cal, ch = R["calibrator"], R["chosen"]
    args = SimpleNamespace(min_gt=6, max_ref_sigma_m=0.30, max_ref_rms_px=3.0, ref_sigma=3.0)
    items, _ = er.build_items(d, "test", args)
    cand = [items[i] for i in np.linspace(0, len(items) - 1, a.scan).astype(int)]
    shown = []
    for it in cand:
        if len(shown) >= a.n: break
        r = d["splits"]["test"][it["i"]]; path = find_img(r["file"], a.img_root)
        if path is None: continue
        img = cv2.cvtColor(cv2.resize(cv2.imread(path), (IMG_W, IMG_H)), cv2.COLOR_BGR2RGB)
        mk = it["conf"] > er.CONF_THR; sg = er.sigma_cal(cal, it["sraw"], it["conf"])
        f = hg.fit_ua(it["ids"][mk], it["uv"][mk], sg[mk], sigma_sys=ch["sigma_sys"], tau2=ch["tau2"])
        if f is None: continue
        pl = detect_players(img, a.device)
        sc = offside_scene(f.theta, f.cov, pl)
        if sc is None: continue
        shown.append((img, f, sc, pl, os.path.basename(path)))
        print(os.path.basename(path), sc["verdict"], f"gap={sc['gap']*100:.0f} sig={sc['sig']*100:.0f} z={sc['z']:.1f} игроков={sc['n']}")
    cols = min(3, len(shown)); rows = int(np.ceil(len(shown) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(6.4 * cols, 3.6 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax, (img, f, sc, pl, nm) in zip(axs, shown): draw(ax, img, f.theta, f.cov, sc, pl, f"кадр {nm}")
    for ax in axs[len(shown):]: ax.axis("off")
    plt.tight_layout(); out = os.path.join(a.out, "fig_offside_real.png"); plt.savefig(out, dpi=150); print("сохранено", out)


if __name__ == "__main__":
    main()
