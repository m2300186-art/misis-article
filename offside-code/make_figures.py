"""Рисунки для статьи по results/*.json (matplotlib, палитра Окабе-Ито)."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pitch_model as pm
from camera import Camera

C = {"dlt": "#999999", "ransac": "#E69F00", "lmeds": "#56B4E9", "ua": "#009E73",
     "ua+ema": "#CC79A7", "ua+kf": "#D55E00", "ua_nosigma": "#0072B2"}
LBL = {"dlt": "DLT", "ransac": "RANSAC+LM", "lmeds": "LMedS", "ua": "UA-Offside",
       "ua+ema": "UA-Offside+EMA", "ua+kf": "UA-Offside+KF", "ua_nosigma": "UA без σ"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})
OUT = "article"


def mean_over_seeds(P, m, k):
    return float(np.mean([P[s][m][k] for s in P if s.isdigit() and m in P[s]]))


def fig_synth_main(R):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    methods = ["dlt", "ransac", "lmeds", "ua", "ua+ema", "ua+kf"]
    for ax, (pn, title) in zip(axs, (("good", "Хороший детектор"), ("medium", "Средний"), ("poor", "Слабый"))):
        P = R["profiles"][pn]["main"]
        med = [mean_over_seeds(P, m, "line_med_cm") for m in methods]
        p95 = [mean_over_seeds(P, m, "line_p95_cm") for m in methods]
        x = np.arange(len(methods)); w = 0.38
        ax.bar(x - w / 2, med, w, color=[C[m] for m in methods], label="медиана")
        ax.bar(x + w / 2, p95, w, color=[C[m] for m in methods], alpha=0.45, label="95-й процентиль")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([LBL[m] for m in methods], rotation=40, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
    axs[0].set_ylabel("ошибка линии офсайда, см (лог. шкала)")
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_synth_main.png", dpi=200); plt.close(fig)


def fig_real_main(Rr):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
    methods = ["dlt", "ransac", "lmeds", "ua_raw", "ua_const", "ua"]
    LBL.update({"ua_raw": "UA, σ детектора", "ua_const": "UA, σ=const", "ua": "UA-Offside"})
    C.update({"ua_raw": "#0072B2", "ua_const": "#56B4E9"})
    st = Rr["summary"]
    x = np.arange(len(methods)); w = 0.38
    axs[0].bar(x - w / 2, [st[m]["line_med_cm"] for m in methods], w, color=[C[m] for m in methods], label="медиана")
    axs[0].bar(x + w / 2, [st[m]["line_p95_cm"] for m in methods], w, color=[C[m] for m in methods], alpha=0.45, label="95-й процентиль")
    axs[0].set_yscale("log"); axs[0].set_xticks(x)
    axs[0].set_xticklabels([LBL[m] for m in methods], rotation=35, ha="right", fontsize=8)
    axs[0].set_ylabel("ошибка линии офсайда, см"); axs[0].legend(fontsize=8, frameon=False)
    axs[0].set_title("SoccerNet, test", fontsize=10)
    bins = ["0.0-0.1", "0.1-0.25", "0.25-0.5", "0.5-1.0"]
    xb = np.arange(len(bins))
    for i, m in enumerate(["dlt", "ransac", "lmeds", "ua"]):
        axs[1].bar(xb + (i - 1.5) * 0.2, [100 * st[m][f"dec_err_{b}"] for b in bins], 0.2, color=C[m], label=LBL[m])
    axs[1].set_xticks(xb); axs[1].set_xticklabels(["<10", "10–25", "25–50", "50–100"])
    axs[1].set_xlabel("истинный зазор между игроками, см"); axs[1].set_ylabel("ошибка решения, %")
    axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_real_main.png", dpi=200); plt.close(fig)


def fig_risk(R, Rr):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
    s = {"kf_z_rule": ("UA-Offside+KF, правило z", C["ua+kf"], "-"),
         "kf_fixed_margin": ("UA-Offside+KF, фикс. порог", C["ua+kf"], "--"),
         "ransac_fixed_margin": ("RANSAC+LM, фикс. порог", C["ransac"], "--")}
    for k, (lab, col, ls) in s.items():
        d = R["risk_coverage"][k]
        axs[0].plot(d["cov"], np.array(d["risk"]) * 100, color=col, ls=ls, label=f"{lab} (AURC {d['aurc']:.4f})")
    axs[0].set_title("Синтетический бенчмарк", fontsize=10)
    s2 = {"ua_zscore": ("UA-Offside, правило z", C["ua"], "-"),
          "ua_fixed_margin": ("UA-Offside, фикс. порог", C["ua"], "--"),
          "ransac_fixed_margin": ("RANSAC+LM, фикс. порог", C["ransac"], "--"),
          "dlt_fixed_margin": ("DLT, фикс. порог", C["dlt"], ":")}
    for k, (lab, col, ls) in s2.items():
        d = Rr["risk_coverage"][k]
        axs[1].plot(d["cov"], np.array(d["risk"]) * 100, color=col, ls=ls, label=f"{lab} (AURC {d['aurc']:.4f})")
    axs[1].set_title("SoccerNet, test", fontsize=10)
    for ax in axs:
        ax.set_xlabel("доля решений, по которым принято решение"); ax.legend(fontsize=7.5, frameon=False)
    axs[0].set_ylabel("ошибка решения, % (пары с зазором < 1 м)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_risk.png", dpi=200); plt.close(fig)


def fig_sweeps(R):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.5))
    sw = R["calib_sweep"]
    keys = ["0.0", "0.3", "0.6", "1.0", "inf"]
    for m in ("ransac", "ua", "ua+kf"):
        axs[0].plot(range(5), [sw[k][m]["line_med_cm"] for k in keys], "o-", color=C[m], label=LBL[m])
    axs[0].set_xticks(range(5)); axs[0].set_xticklabels(["0", "0.3", "0.6", "1.0", "σ неинф."])
    axs[0].set_xlabel("шум калибровки σ детектора (τ)"); axs[0].set_ylabel("медиана ошибки линии, см")
    cs = R["corr_sweep"]
    rk = ["0.0", "0.5", "0.9"]
    for m in ("ransac", "ua", "ua+ema", "ua+kf"):
        axs[1].plot(range(3), [cs[k][m]["line_med_cm"] for k in rk], "o-", color=C[m], label=LBL[m])
    axs[1].set_xticks(range(3)); axs[1].set_xticklabels(rk)
    axs[1].set_xlabel("доля устойчивой во времени ошибки детектора ρ")
    for ax in axs:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_sweeps.png", dpi=200); plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 2.6)); ax.axis("off")
    boxes = ["Кадр\nтрансляции", "Детектор\nключевых точек\n(тепловые карты)", "Точки (x, y)\n+ σ, conf",
             "MSAC по\nМахаланобису", "Взвешенный LM\n+ ковариация\nCov(θ)", "Фильтр Калмана\nпо θ\n(строб)", "Линия офсайда\nX ± 1.96σ,\nP(офсайд)"]
    xs = np.linspace(0.07, 0.93, len(boxes))
    for i, (x, t) in enumerate(zip(xs, boxes)):
        ax.text(x, 0.5, t, ha="center", va="center", fontsize=8.5, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.45", fc="#E8F1FA" if i not in (3, 4, 5) else "#FDEBD3", ec="#555"))
        if i < len(boxes) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.062, 0.5), xytext=(x + 0.062, 0.5), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#333"))
    fig.savefig(f"{OUT}/fig_pipeline.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def fig_synth_example():
    ann = json.load(open("data/annotations.json"))["frames"]
    fr = [f for f in ann if f["split"] == "test"][5]
    im = cv2.imread("data/" + fr["file"])[:, :, ::-1].copy()
    for k in fr["keypoints"]:
        if k["visible"]:
            col = (255, 60, 60) if k["occluded"] else (255, 255, 0)
            cv2.circle(im, (int(k["x"]), int(k["y"])), 7, col, 2, cv2.LINE_AA)
    H = np.array(fr["H"])
    # линия офсайда X = x0 через игрока
    pl = [p for p in fr["players"] if p["visible"]]
    p0 = sorted(pl, key=lambda p: p["X"])[len(pl) // 2]
    ys = np.linspace(-34, 34, 60)
    pts = H @ np.stack([np.full_like(ys, p0["X"]), ys, np.ones_like(ys)])
    uv = (pts[:2] / pts[2]).T
    cv2.polylines(im, [uv.astype(np.int32)], False, (255, 0, 255), 3, cv2.LINE_AA)
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.imshow(im); ax.axis("off")
    fig.savefig(f"{OUT}/fig_synth_example.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def fig_cdf_real():
    z = np.load("results/real_raw.npz")
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for m in ("dlt", "ransac", "lmeds", "ua"):
        e = np.sort(np.abs(z[f"e_{m}"]) * 100)
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), color=C[m], label=LBL[m])
    ax.set_xscale("log"); ax.set_xlim(0.3, 1000); ax.set_xlabel("|ошибка линии офсайда|, см (лог. шкала)")
    ax.set_ylabel("доля точек"); ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_cdf_real.png", dpi=200); plt.close(fig)


def fig_ndet(E):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    bins = list(E["by_n_detections"].keys()); x = np.arange(len(bins))
    for i, m in enumerate(("dlt", "ransac", "lmeds", "ua")):
        ax.bar(x + (i - 1.5) * 0.2, [E["by_n_detections"][b][m] for b in bins], 0.2, color=C[m], label=LBL[m])
    ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={E['by_n_detections'][b]['n']})" for b in bins])
    ax.set_xlabel("число принятых детекций в кадре"); ax.set_ylabel("медиана |ошибки линии|, см")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_ndet.png", dpi=200); plt.close(fig)


def fig_sigma_quintiles(Rr):
    import eval_real as ev
    d = json.load(open("data/preds.json")); names = d["keypoint_names"]; cal = Rr["calibrator"]
    raw, cs, err = [], [], []
    for r in d["splits"]["test"]:
        for p in r["pred"]:
            n = names[p["id"]]
            if p["conf"] > Rr["conf_thr"] and n in r["gt"]:
                raw.append(p["sigma_raw"]); err.append(np.hypot(p["x"] - r["gt"][n][0], p["y"] - r["gt"][n][1]))
                cs.append(float(ev.sigma_cal(cal, np.array([p["sigma_raw"]]), np.array([p["conf"]]))[0]))
    raw, cs, err = map(np.array, (raw, cs, err))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, v, ttl in ((axs[0], raw, "σ по тепловой карте"), (axs[1], cs, "калиброванная σ")):
        q = np.quantile(v, np.linspace(0, 1, 6)); idx = np.clip(np.searchsorted(q, v, side="right") - 1, 0, 4)
        med = [np.median(err[idx == k]) for k in range(5)]; p90 = [np.percentile(err[idx == k], 90) for k in range(5)]
        sg = [np.median(v[idx == k]) for k in range(5)]
        ax.plot(range(5), med, "o-", color=C["ua"], label="медиана ошибки"); ax.plot(range(5), p90, "s--", color=C["ua+kf"], label="90-й процентиль")
        ax.plot(range(5), sg, "^:", color="#777", label="медиана σ")
        ax.set_xticks(range(5)); ax.set_xticklabels([f"Q{k + 1}" for k in range(5)]); ax.set_xlabel(f"квинтиль: {ttl}")
    axs[0].set_ylabel("пиксели (кадр 1280×720)"); axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_sigma_quintiles.png", dpi=200); plt.close(fig)


def fig_det_types(E):
    g = E["detector_by_type"]; names = list(g); x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.bar(x - 0.2, [g[k]["median_px"] for k in names], 0.4, color=C["ua"], label="медиана")
    ax.bar(x + 0.2, [g[k]["p95_px"] for k in names], 0.4, color=C["ua"], alpha=0.45, label="95-й процентиль")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}\n(n={g[k]['n']})" for k in names], fontsize=7.5)
    ax.set_ylabel("ошибка точки, px"); ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_det_types.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    R = json.load(open("results/results.json"))
    Rr = json.load(open("results/real.json")); E = json.load(open("results/real_extra.json"))
    fig_pipeline(); fig_synth_example(); fig_synth_main(R); fig_real_main(Rr)
    fig_risk(R, Rr); fig_sweeps(R); fig_cdf_real(); fig_ndet(E); fig_sigma_quintiles(Rr); fig_det_types(E)
    print("рисунки сохранены в", OUT)
