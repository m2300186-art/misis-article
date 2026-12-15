"""Оценка геометрического блока на РЕАЛЬНЫХ предсказаниях детектора (SoccerNet Camera Calibration).

Протокол:
  * эталон (псевдоэталон): гомография, подогнанная по эталонным ключевым точкам кадра (пересечения линий
    разметки SoccerNet); кадр берётся, если GT-точек >= min_gt, все они согласованы с гомографией,
    RMS < max_ref_rms_px, а неопределённость эталонной линии (медиана sigma_X) < max_ref_sigma_m;
  * калибровка sigma детектора и параметры метода (sigma_sys, tau2) подбираются на valid, оценка - на test;
  * ошибка линии офсайда - расхождение координаты X предсказанной и эталонной гомографий для
    случайных видимых точек земли; зазор между двумя точками - разность их X.

  python3 eval_real.py --preds data/preds.json --out results
"""
import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

import homography as hg
import pitch_model as pm
import run_experiments as rx
from camera import IMG_H, IMG_W

CONF_THR = 0.3


def to_pm_ids(names):
    return np.array([pm.KP_NAMES.index(n) for n in names], int)


def ref_fit(r, ref_sigma):
    names = list(r["gt"].keys())
    ids = to_pm_ids(names)
    uv = np.array([r["gt"][n] for n in names], float)
    f = hg.fit_ua(ids, uv, np.full(len(ids), ref_sigma), min_inl=min(5, len(ids)))
    if f is None or f.n_in < len(ids):
        return None
    pr = hg.apply_Hn(f.theta, hg.norm_world(pm.KP_WORLD[ids]))
    rms = float(np.sqrt(np.mean(np.sum((pr * hg.SI + [IMG_W / 2, IMG_H / 2] - uv) ** 2, 1))))
    return f, rms


def world_pairs(theta_ref, rng, n_cand=500):
    Hn = hg.theta_to_Hn(theta_ref)
    X = np.c_[rng.uniform(-pm.HL, pm.HL, n_cand), rng.uniform(-pm.HW, pm.HW, n_cand)]
    p = hg.norm_world(X) @ Hn[:, :2].T + Hn[:, 2]
    ok = p[:, 2] > 1e-6
    uv = p[:, :2] / np.where(ok, p[:, 2], 1)[:, None] * hg.SI + [IMG_W / 2, IMG_H / 2]
    m = ok & (uv[:, 0] >= 0) & (uv[:, 0] < IMG_W) & (uv[:, 1] >= 0) & (uv[:, 1] < IMG_H)
    uv, X = uv[m], X[m, 0]
    if len(X) < 6:
        return None
    ia, id_ = np.triu_indices(len(X), 1)
    dt = np.abs(X[ia] - X[id_])
    near, far = np.where(dt < 1.0)[0], np.where(dt >= 1.0)[0]
    sel = []
    if len(near):
        sel += list(rng.choice(near, min(25, len(near)), replace=False))
    if len(far):
        sel += list(rng.choice(far, min(15, len(far)), replace=False))
    sel = np.array(sel, int)
    return uv, X, ia[sel], id_[sel]


def build_items(d, split, args):
    names = d["keypoint_names"]
    frames = d["splits"][split]
    sel = dict(total=len(frames), gt_lt_min=0, ref_fail=0, ref_rms=0, ref_sigma=0, used=0)
    items = []
    for i, r in enumerate(frames):
        if len(r["gt"]) < args.min_gt:
            sel["gt_lt_min"] += 1
            continue
        ref = ref_fit(r, args.ref_sigma)
        if ref is None:
            sel["ref_fail"] += 1
            continue
        f, rms = ref
        if rms > args.max_ref_rms_px:
            sel["ref_rms"] += 1
            continue
        pr = world_pairs(f.theta, np.random.default_rng([i, 4242]))
        if pr is None:
            sel["ref_fail"] += 1
            continue
        _, G = hg.x_and_grad(f.theta, pr[0])
        sigX = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", G, f.cov, G), 0))
        if np.median(sigX) > args.max_ref_sigma_m:
            sel["ref_sigma"] += 1
            continue
        pids = to_pm_ids([names[p["id"]] for p in r["pred"]])
        items.append(dict(i=i, ids=pids,
                          uv=np.array([[p["x"], p["y"]] for p in r["pred"]], float),
                          conf=np.array([p["conf"] for p in r["pred"]], float),
                          sraw=np.array([p["sigma_raw"] for p in r["pred"]], float),
                          pairs=pr))
        sel["used"] += 1
    return items, sel


# ---------------------------------------------------------------- калибровка sigma детектора
def _feat(sraw, conf):
    return np.stack([np.log(np.maximum(sraw, 1e-3)), conf, np.ones_like(sraw)], 1)


def fit_sigma_calibrator(d, split, conf_thr=CONF_THR):
    """log e = w0*log(sigma_raw) + w1*conf + w2 по valid; c - масштаб под Рэлея (медиана = 1.1774 sigma)."""
    names = d["keypoint_names"]
    X, e = [], []
    for r in d["splits"][split]:
        for p in r["pred"]:
            n = names[p["id"]]
            if p["conf"] > conf_thr and n in r["gt"]:
                X.append([p["sigma_raw"], p["conf"]])
                e.append(np.hypot(p["x"] - r["gt"][n][0], p["y"] - r["gt"][n][1]))
    X, e = np.array(X), np.array(e)
    F = _feat(X[:, 0], X[:, 1])
    w, *_ = np.linalg.lstsq(F, np.log(np.maximum(e, 0.05)), rcond=None)
    base = np.exp(F @ w)
    c = float(np.median(e / base) / 1.1774)
    return dict(w=w.tolist(), c=c, n=int(len(e)),
                spearman_raw=float(spearmanr(X[:, 0], e)[0]), spearman_cal=float(spearmanr(c * base, e)[0]))


def sigma_cal(cal, sraw, conf):
    return cal["c"] * np.exp(_feat(sraw, conf) @ np.array(cal["w"]))


# ---------------------------------------------------------------- прогон методов
def run_methods(items, methods, conf_thr, sigfun):
    res = {m: [] for m in methods}
    for it in items:
        mk = it["conf"] > conf_thr
        ids, uv = it["ids"][mk], it["uv"][mk]
        sg_all = sigfun(it)
        key = (it["i"], it["i"])
        for name, (fn, kw) in methods.items():
            sg = sg_all[mk] if name != "ua_const" else sg_all[mk]
            t0 = time.perf_counter()
            f = fn(ids, uv, sg, **kw) if len(ids) >= 4 else None
            ms = (time.perf_counter() - t0) * 1e3
            rec = dict(key=key, ok=f is not None, ms=ms, n_in=(f.n_in if f else 0), n_det=len(ids))
            if f is not None:
                rec.update(rx.eval_frame(f.theta, f.cov if name.startswith("ua") else None, it["pairs"]))
            res[name].append(rec)
    return res


def ua_methods(sys_, tau2):
    kw = dict(sigma_sys=sys_, tau2=tau2)
    return {"dlt": (hg.fit_dlt_all, {}), "ransac": (hg.fit_ransac_cv, {}), "lmeds": (hg.fit_lmeds, {}),
            "ua_raw": (hg.fit_ua, {}), "ua_const": (hg.fit_ua, {"use_sigma": False}), "ua": (hg.fit_ua, kw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/preds.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min_gt", type=int, default=6)
    ap.add_argument("--ref_sigma", type=float, default=3.0)
    ap.add_argument("--max_ref_rms_px", type=float, default=3.0)
    ap.add_argument("--max_ref_sigma_m", type=float, default=0.30)
    a = ap.parse_args()
    d = json.load(open(a.preds))
    args = SimpleNamespace(min_gt=a.min_gt, max_ref_sigma_m=a.max_ref_sigma_m,
                           max_ref_rms_px=a.max_ref_rms_px, ref_sigma=a.ref_sigma)
    cal = fit_sigma_calibrator(d, "valid")
    print("калибратор:", cal)
    sigfun = lambda it: sigma_cal(cal, it["sraw"], it["conf"])
    items_v, sel_v = build_items(d, "valid", args)
    items_t, sel_t = build_items(d, "test", args)
    print("отбор valid:", sel_v, "\nотбор test:", sel_t)

    # подбор (sigma_sys, tau2) на valid по медиане ошибки линии
    grid = {}
    for s in (0.0, 1.0, 2.0, 3.0):
        for t2 in (hg.CHI2_2D_99, 16.27):
            res = run_methods(items_v, {"ua": (hg.fit_ua, dict(sigma_sys=s, tau2=t2))}, CONF_THR, sigfun)
            S = rx.stack(res["ua"])
            st = rx.stats(S)
            grid[f"sys={s},tau2={t2:g}"] = dict(med_cm=st["line_med_cm"], p95_cm=st["line_p95_cm"],
                                                compl=float(np.mean([r["ok"] for r in res["ua"]])))
    best = min(grid, key=lambda k: grid[k]["med_cm"])
    chosen = dict(sigma_sys=float(best.split(",")[0][4:]), tau2=float(best.split("tau2=")[1]))
    print("выбрано на valid:", chosen)

    methods = ua_methods(chosen["sigma_sys"], chosen["tau2"])
    res = run_methods(items_t, methods, CONF_THR, sigfun)
    names = list(methods)
    out = dict(conf_thr=CONF_THR, calibrator=cal, valid_selection=sel_v, test_selection=sel_t,
               grid=grid, chosen=chosen, net_ms=d["net_ms_per_image"],
               summary=rx.summarize(res, names, common=True),
               summary_all=rx.summarize(res, names, common=False))
    keys = None
    for m in ("dlt", "ransac", "ua"):
        ks = {r["key"] for r in res[m] if r["ok"]}
        keys = ks if keys is None else keys & ks
    Sua, Sdl, Srn = (rx.stack(res[m], keys) for m in ("ua", "dlt", "ransac"))
    rc = {}
    for nm, S, sc in (("ua_zscore", Sua, np.abs(Sua["d_est"]) / np.maximum(Sua["sigD"], 1e-9)),
                      ("ua_fixed_margin", Sua, np.abs(Sua["d_est"])),
                      ("dlt_fixed_margin", Sdl, np.abs(Sdl["d_est"])),
                      ("ransac_fixed_margin", Srn, np.abs(Srn["d_est"]))):
        cov, cum, aurc = rx.risk_coverage(S, sc)
        rc[nm] = dict(cov=cov[::40].tolist(), risk=cum[::40].tolist(), aurc=aurc)
    out["risk_coverage"] = rc
    json.dump(out, open(f"{a.out}/real.json", "w"), indent=1, default=float)
    print("\nметод        полнота  линия мед/p95 см   разность мед/p95   решение <10 / 10-25 / 25-50 / 50-100 см")
    for m, st in out["summary"].items():
        print(f"{m:9s} {st['completeness']:7.3f}  {st['line_med_cm']:6.2f}/{st['line_p95_cm']:7.1f}   "
              f"{st['gap_med_cm']:5.2f}/{st['gap_p95_cm']:6.1f}   {st['dec_err_0.0-0.1']:.3f} / {st['dec_err_0.1-0.25']:.3f} / "
              f"{st['dec_err_0.25-0.5']:.3f} / {st['dec_err_0.5-1.0']:.3f}"
              + (f"   cov95 {st['cover95_line']:.2f}/{st['cover95_gap']:.2f}" if "cover95_line" in st else ""))
    print("AURC:", {k: round(v["aurc"], 4) for k, v in rc.items()})


if __name__ == "__main__":
    main()
