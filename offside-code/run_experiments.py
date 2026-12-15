"""Эксперименты на синтетическом бенчмарке (CPU). Все числа статьи берутся из results/*.json.

  python3 run_experiments.py --data data --out results --seeds 0 1 2
"""
import argparse
import dataclasses
import json
import pickle
import time
from collections import defaultdict

import numpy as np

import detector_sim as ds
import homography as hg
from tracker import HomographyKF

BINS = [0.0, 0.10, 0.25, 0.50, 1.0, np.inf]


def load(data):
    with open(f"{data}/annotations.json") as f:
        return json.load(f)["frames"]


def clips_of(frames, split):
    d = defaultdict(list)
    for fr in frames:
        if fr["split"] == split:
            d[fr["clip"]].append(fr)
    return {c: sorted(v, key=lambda r: r["frame"]) for c, v in d.items()}


def accel_sigma(frames):
    """СКО второй разности параметров гомографии по обучающей выборке (эталон)."""
    acc = []
    for c, fl in clips_of(frames, "train").items():
        th = np.array([hg.H_to_theta(np.array(f["H"])) for f in fl])
        acc.append(th[2:] - 2 * th[1:-1] + th[:-2])
    acc = np.concatenate(acc)
    lo, hi = np.percentile(acc, [1, 99], axis=0)
    return np.clip(acc, lo, hi).std(0) + 1e-9


def frame_pairs(fr, rng):
    pl = [p for p in fr["players"] if p["visible"]]
    if len(pl) < 2:
        return None
    uv = np.array([[p["u"], p["v"]] for p in pl])
    X = np.array([p["X"] for p in pl])
    ia, id_ = np.triu_indices(len(pl), 1)
    dt = np.abs(X[ia] - X[id_])
    near = np.where(dt < 1.0)[0]
    far = np.where(dt >= 1.0)[0]
    sel = []
    if len(near):
        sel += list(rng.choice(near, min(25, len(near)), replace=False))
    if len(far):
        sel += list(rng.choice(far, min(15, len(far)), replace=False))
    sel = np.array(sel, int)
    return uv, X, ia[sel], id_[sel]


def eval_frame(theta, cov, pr):
    uv, X, ia, id_ = pr
    Xh, G = hg.x_and_grad(theta, uv)
    e = Xh - X
    d_true = X[ia] - X[id_]
    d_est = Xh[ia] - Xh[id_]
    out = dict(e=e, d_true=d_true, d_est=d_est)
    if cov is not None:
        g = G[ia] - G[id_]
        out["sigD"] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", g, cov, g), 0))
        out["sigX"] = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", G, cov, G), 0))
    return out


def run_split(frames, split, profile, seed, kf_kappa, acc_sig, methods_cfg, with_kf=True):
    """Возвращает {метод: список записей по кадрам}."""
    res = defaultdict(list)
    for clip, fl in clips_of(frames, split).items():
        kf = HomographyKF(acc_sig, kappa=kf_kappa) if with_kf else None
        kf_ng = HomographyKF(acc_sig, kappa=kf_kappa, gate=np.inf) if with_kf else None
        ema = None
        for fr in fl:
            rng = np.random.default_rng([seed, clip, fr["frame"], 12345])
            ids, uv, sg = ds.simulate(fr, profile, rng, persist=(seed, clip))
            pr = frame_pairs(fr, np.random.default_rng([clip, fr["frame"], 777]))
            if pr is None:
                continue
            key = (clip, fr["frame"])
            fits = {}
            for name, (fn, kw) in methods_cfg.items():
                t0 = time.perf_counter()
                f = fn(ids, uv, sg, **kw) if len(ids) >= 4 else None
                if f is not None and not hg.usable(f):
                    f = None
                ms = (time.perf_counter() - t0) * 1e3
                fits[name] = f
                rec = dict(key=key, ok=f is not None, ms=ms, n_in=(f.n_in if f else 0), n_det=len(ids))
                if f is not None:
                    has_cov = name.startswith("ua")
                    rec.update(eval_frame(f.theta, f.cov if has_cov else None, pr))
                res[name].append(rec)
            if with_kf:
                f = fits["ua"]
                for nm, filt in (("ua+kf", kf), ("ua+kf_nogate", kf_ng)):
                    t0 = time.perf_counter()
                    th, P = filt.step(f.theta if f else None, f.cov if f else None)
                    if th is not None and not hg.usable(hg.Fit(th, P, np.ones(1, bool), 1)):
                        th = None
                    ms = (time.perf_counter() - t0) * 1e3
                    rec = dict(key=key, ok=th is not None, ms=ms, n_in=(f.n_in if f else 0), n_det=len(ids))
                    if th is not None:
                        rec.update(eval_frame(th, P, pr))
                    res[nm].append(rec)
                # наивное экспоненциальное сглаживание (базовый временной фильтр)
                if f is not None:
                    ema = f.theta.copy() if ema is None else 0.5 * ema + 0.5 * f.theta
                rec = dict(key=key, ok=ema is not None, ms=0.0, n_in=(f.n_in if f else 0), n_det=len(ids))
                if ema is not None:
                    rec.update(eval_frame(ema, None, pr))
                res["ua+ema"].append(rec)
    return res


MAIN_CFG = {
    "dlt": (hg.fit_dlt_all, {}),
    "ransac": (hg.fit_ransac_cv, {}),
    "lmeds": (hg.fit_lmeds, {}),
    "ua": (hg.fit_ua, {}),
}
ABL_CFG = {
    "ua": (hg.fit_ua, {}),
    "ua_nosigma": (hg.fit_ua, {"use_sigma": False}),
    "ua_nobust": (hg.fit_ua, {"robust_loss": "linear"}),
    "ua_norefine": (hg.fit_ua, {"refine": False}),
}


# ------------------------------------------------------------------ агрегирование
def stack(recs, common=None):
    ok = [r for r in recs if r["ok"] and (common is None or r["key"] in common)]
    if not ok:
        return None
    cat = lambda k: np.concatenate([r[k] for r in ok if k in r]) if any(k in r for r in ok) else None
    clip = np.concatenate([[r["key"][0]] * len(r["e"]) for r in ok])
    pclip = np.concatenate([[r["key"][0]] * len(r["d_true"]) for r in ok])
    return dict(e=cat("e"), clip=clip, d_true=cat("d_true"), d_est=cat("d_est"), pclip=pclip,
                sigD=cat("sigD"), sigX=cat("sigX"))


def stats(S, idx_clips=None):
    """Основные метрики по стеку; idx_clips - клипы для бутстрэпа (с повторами)."""
    if idx_clips is not None:
        m = np.concatenate([np.where(S["clip"] == c)[0] for c in idx_clips])
        mp = np.concatenate([np.where(S["pclip"] == c)[0] for c in idx_clips])
    else:
        m, mp = np.arange(len(S["e"])), np.arange(len(S["d_true"]))
    ae = np.abs(S["e"][m]) * 100
    dt, de = S["d_true"][mp], S["d_est"][mp]
    out = dict(line_med_cm=float(np.median(ae)), line_p95_cm=float(np.percentile(ae, 95)),
               gap_med_cm=float(np.median(np.abs(de - dt)) * 100),
               gap_p95_cm=float(np.percentile(np.abs(de - dt), 95) * 100))
    wrong = (np.sign(de) != np.sign(dt))
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        mk = (np.abs(dt) >= lo) & (np.abs(dt) < hi)
        out[f"dec_err_{lo}-{hi}"] = float(wrong[mk].mean()) if mk.any() else float("nan")
    return out


def boot(S, n=200, seed=0):
    clips = np.unique(S["clip"])
    rng = np.random.default_rng(seed)
    vals = defaultdict(list)
    for _ in range(n):
        st = stats(S, rng.choice(clips, len(clips)))
        for k, v in st.items():
            vals[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in vals.items()}


def summarize(res, methods, common=True):
    keys = None
    if common:
        for m in methods:
            ks = {r["key"] for r in res[m] if r["ok"]}
            keys = ks if keys is None else keys & ks
    allk = {r["key"] for r in res[methods[0]]}
    out = {}
    for m in methods:
        S = stack(res[m], keys)
        if S is None:
            continue
        st = stats(S)
        st["ci"] = boot(S, 150)
        st["completeness"] = float(np.mean([r["ok"] for r in res[m]]))
        st["frames"] = len(res[m])
        st["common_frames"] = len(keys) if keys is not None else len(allk)
        st["ms_mean"] = float(np.mean([r["ms"] for r in res[m]]))
        if S["sigD"] is not None:
            z = np.abs(S["e"]) / np.maximum(S["sigX"], 1e-9)
            zd = np.abs(S["d_est"] - S["d_true"]) / np.maximum(S["sigD"], 1e-9)
            st["cover95_line"] = float((z < 1.96).mean())
            st["cover95_gap"] = float((zd < 1.96).mean())
            st["sigX_med_cm"] = float(np.median(S["sigX"]) * 100)
            st["sigD_med_cm"] = float(np.median(S["sigD"]) * 100)
        out[m] = st
    return out


def risk_coverage(S, score, dmax=1.0):
    """Ошибка решения при отказе от наименее уверенных пар. score: больше = увереннее."""
    mk = np.abs(S["d_true"]) < dmax
    wrong = (np.sign(S["d_est"]) != np.sign(S["d_true"]))[mk]
    sc = score[mk]
    order = np.argsort(-sc)
    cum = np.cumsum(wrong[order]) / np.arange(1, len(order) + 1)
    cov = np.arange(1, len(order) + 1) / len(order)
    return cov, cum, float(cum.mean())


def tune_kappa(frames, acc_sig):
    best = (None, 1e9)
    rows = {}
    for kappa in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        res = run_split(frames, "val", ds.PROFILES["medium"], 100, kappa, acc_sig, {"ua": MAIN_CFG["ua"]})
        S = stack(res["ua+kf"])
        v = float(np.median(np.abs(S["e"])) * 100)
        rows[kappa] = v
        if v < best[1]:
            best = (kappa, v)
    return best[0], rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quick", action="store_true", help="только 'medium', один seed")
    a = ap.parse_args()
    frames = load(a.data)
    acc = accel_sigma(frames)
    print("sigma ускорения theta:", np.round(acc, 5))
    kappa, rows = tune_kappa(frames, acc)
    print("kappa (валидация):", kappa, rows)
    out = dict(kappa=kappa, kappa_grid=rows, acc_sigma=acc.tolist(), seeds=a.seeds, profiles={})
    profs = ["medium"] if a.quick else ["good", "medium", "poor"]
    seeds = a.seeds[:1] if a.quick else a.seeds
    raw, raw_res = {}, {}
    for pn in profs:
        P = ds.PROFILES[pn]
        agg_main, agg_abl = defaultdict(list), defaultdict(list)
        for sd in seeds:
            t0 = time.time()
            res = run_split(frames, "test", P, sd, kappa, acc, MAIN_CFG)
            main_methods = ["dlt", "ransac", "lmeds", "ua", "ua+ema", "ua+kf"]
            agg_main[sd] = summarize(res, main_methods)
            agg_main[f"{sd}_nogate"] = summarize(res, ["ua+kf", "ua+kf_nogate"])
            if sd == seeds[0]:
                raw[pn] = {m: stack(res[m]) for m in ("ransac", "ua", "ua+kf")}
                raw_res[pn] = {m: res[m] for m in ("ransac", "ua", "ua+kf")}
            res2 = run_split(frames, "test", P, sd, kappa, acc, ABL_CFG, with_kf=False)
            agg_abl[sd] = summarize(res2, list(ABL_CFG))
            print(pn, "seed", sd, "готово за", round(time.time() - t0), "с", flush=True)
        out["profiles"][pn] = dict(main=dict(agg_main), ablation=dict(agg_abl))
    # калибровка sigma_hat: чувствительность к неинформативной/плохой sigma
    sweep = {}
    if not a.quick:
        for tau in (0.0, 0.3, 0.6, 1.0, float("inf")):
            P = dataclasses.replace(ds.PROFILES["medium"], calib_tau=tau)
            res = run_split(frames, "test", P, 0, kappa, acc, {"ransac": MAIN_CFG["ransac"], "ua": MAIN_CFG["ua"]})
            sweep[str(tau)] = summarize(res, ["ransac", "ua", "ua+kf"])
            print("tau", tau, "готово", flush=True)
    out["calib_sweep"] = sweep
    # риск-покрытие (medium, seed 0) - на ОБЩИХ кадрах для всех трёх методов
    if "medium" in raw_res:
        rr = raw_res["medium"]
        keys = None
        for m in ("ransac", "ua", "ua+kf"):
            ks = {x["key"] for x in rr[m] if x["ok"]}
            keys = ks if keys is None else keys & ks
        S = stack(rr["ua+kf"], keys); Su = stack(rr["ua"], keys); S1 = stack(rr["ransac"], keys)
        rc = {}
        for nm, SS, sc in (("kf_z_rule", S, np.abs(S["d_est"]) / np.maximum(S["sigD"], 1e-9)),
                           ("kf_fixed_margin", S, np.abs(S["d_est"])),
                           ("ua_z_rule", Su, np.abs(Su["d_est"]) / np.maximum(Su["sigD"], 1e-9)),
                           ("ua_fixed_margin", Su, np.abs(Su["d_est"])),
                           ("ransac_fixed_margin", S1, np.abs(S1["d_est"]))):
            cov, cum, aurc = risk_coverage(SS, sc)
            rc[nm] = dict(cov=cov[::50].tolist(), risk=cum[::50].tolist(), aurc=aurc, n_pairs=int((np.abs(SS["d_true"]) < 1).sum()))
        out["risk_coverage"] = rc
    # временная корреляция ошибок детектора
    corr = {}
    if not a.quick:
        for rho in (0.0, 0.5, 0.9):
            P = dataclasses.replace(ds.PROFILES["medium"], rho=rho)
            res = run_split(frames, "test", P, 0, kappa, acc, {"ransac": MAIN_CFG["ransac"], "ua": MAIN_CFG["ua"]})
            corr[str(rho)] = summarize(res, ["ransac", "ua", "ua+ema", "ua+kf"])
            print("rho", rho, "готово", flush=True)
    out["corr_sweep"] = corr
    with open(f"{a.out}/results.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: None if o is None else float(o))
    with open(f"{a.out}/raw_arrays.pkl", "wb") as f:
        pickle.dump(raw, f)
    print("сохранено в", a.out)


if __name__ == "__main__":
    main()
