"""Оценка на видео SoccerNet-GSR: положение игроков на поле и решения офсайда.

ЭТАЛОН: bbox_pitch разметки GSR (метры, координаты точки опоры игрока на поле). Камера в GSR не размечена,
поэтому ошибка линии/игрока измеряется ПО ПОЛОЖЕНИЮ ИГРОКОВ, а не по гомографии. Эталон сам получен
разметчиками GSR через калибровку камеры, т.е. содержит собственную ошибку (оценить её нельзя).

Сцены офсайда по эталону: защищающаяся команда - команда вратаря, ближайшего к воротам; ворота - по знаку X вратаря;
защитники = игроки этой команды (с вратарём); предпоследний защитник = второй от ворот; нападающий = самый
выдвинутый игрок другой команды (без вратаря). Δ = X_нап - X_защ (в сторону ворот); Δ>0 - позиция офсайда
(без учёта мяча, момента передачи и правила «активного участия»).

Этап A: роли/команды/индивидуальность игроков - из разметки; проверяется только калибровка камеры.
  fixed    - пара игроков зафиксирована по эталону (чистая ошибка калибровки);
  pipeline - игроков выбирает конвейер по оценённым X (учитывает перестановки соседей).
Этап B: игроки найдены Keypoint R-CNN, команды по цвету формы, ворота - по эвристике (offside_demo.offside_scene).

  python3 gsr_eval.py --preds data/gsr_preds.json --real results/real.json --res results/results.json --out results/gsr.json
"""
import argparse
import json
import multiprocessing as mp
import time
from math import erf, sqrt

import cv2
import numpy as np

import homography as hg
import pitch_model as pm
from eval_real import sigma_cal, to_pm_ids
from tracker import HomographyKF

BINS = [0.0, 0.10, 0.25, 0.50, 1.0, np.inf]
BIN_NAMES = ["<10", "10–25", "25–50", "50–100", "≥100"]
ORI = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
METHODS = ["dlt", "ransac", "ua", "ua_kf", "ua_kf_ext"]
GK_X = 25.0
COAST = 5            # макс. число кадров «вслепую» (без принятого измерения), после чего оценка не выдаётся
_G = {}


# ------------------------------------------------------------------ подгонка по кадрам
def fit_clip(args):
    name, frames = args
    cal, conf_thr, kw = _G["cal"], _G["conf"], _G["kw"]
    out = []
    for fr in frames:
        P = fr["pred"]
        ids = to_pm_ids([_G["names"][p["id"]] for p in P])
        uv = np.array([[p["x"], p["y"]] for p in P], float)
        cf = np.array([p["conf"] for p in P], float)
        sr = np.array([p["sigma_raw"] for p in P], float)
        sg = sigma_cal(cal, sr, cf)
        mk = cf > conf_thr
        rec = {}
        if mk.sum() >= 4:
            t0 = time.perf_counter()
            f = hg.fit_ua(ids[mk], uv[mk], sg[mk], **kw)
            rec["ua_ms"] = (time.perf_counter() - t0) * 1e3
            if f is not None and hg.usable(f):
                rec["ua"] = (f.theta, f.cov)
            for m, fn in (("dlt", hg.fit_dlt_all), ("ransac", hg.fit_ransac_cv)):
                try:
                    g = fn(ids[mk], uv[mk], sg[mk])
                except Exception:
                    g = None
                if g is not None and np.isfinite(g.theta).all():
                    rec[m] = (g.theta, None)
        out.append(rec)
    return name, out


def run_kf(recs, acc, kappa, coast=COAST):
    """Калман по последовательности подгонок UA; возвращает список (theta, cov) или None.
    Оценка выдаётся, только если последнее принятое измерение было не более coast кадров назад."""
    kf = HomographyKF(acc, kappa)
    res = []
    age = 10 ** 6
    for r in recs:
        th, R = r.get("ua", (None, None))
        t, P = kf.step(th, R)
        age = 0 if (th is not None and t is not None and kf.rejected == 0) else age + 1
        res.append((t, P) if (t is not None and age <= coast) else None)
    return res


# ------------------------------------------------------------------ игроки
def est_xy(theta, fr):
    uv = np.array([[p["u"], p["v"]] for p in fr["players"]], float)
    return hg.world_x_from_pixel(theta, uv), uv


def gt_xy(fr, ori):
    return np.array([[p["X"] * ori[0], p["Y"] * ori[1]] for p in fr["players"]], float)


def player_error(theta, fr, ori):
    keep = [i for i, p in enumerate(fr["players"]) if p["role"] in ("player", "goalkeeper")]
    if not keep:
        return None
    E, _ = est_xy(theta, fr)
    G = gt_xy(fr, ori)
    d = E[keep] - G[keep]
    ok = np.isfinite(d).all(1)
    return d[ok] if ok.any() else None


def choose_orientation(tune):
    best, sc = None, {}
    for ori in ORI:
        v = []
        for fr, th in tune:
            d = player_error(th, fr, ori)
            if d is not None:
                v.append(np.hypot(d[:, 0], d[:, 1]))
        sc[str(ori)] = float(np.median(np.concatenate(v))) if v else np.inf
    best = min(ORI, key=lambda o: sc[str(o)])
    return best, sc


def gt_scene(fr, ori):
    """Сцена по эталону или None. Возвращает dict(goal, a, d2, gap, def_idx, att_idx)."""
    P = fr["players"]
    G = gt_xy(fr, ori)
    gk = [i for i, p in enumerate(P) if p["role"] == "goalkeeper" and p["team"] in ("left", "right")]
    if not gk:
        return None
    g = max(gk, key=lambda i: abs(G[i, 0]))
    if abs(G[g, 0]) < 20:
        return None
    team, goal = P[g]["team"], float(np.sign(G[g, 0]))
    D = [i for i, p in enumerate(P) if p["team"] == team and p["role"] in ("player", "goalkeeper")]
    A = [i for i, p in enumerate(P) if p["team"] not in (team, None) and p["role"] == "player"]
    if len(D) < 2 or len(A) < 1:
        return None
    D = sorted(D, key=lambda i: -goal * G[i, 0])
    d2 = D[1]
    a = max(A, key=lambda i: goal * G[i, 0])
    return dict(goal=goal, a=a, d2=d2, gap=float(goal * (G[a, 0] - G[d2, 0])), D=D, A=A)


def collect_sigma(fit, fr, ori, rows):
    th, cov = fit
    keep = [i for i, p in enumerate(fr["players"]) if p["role"] in ("player", "goalkeeper")]
    if not keep:
        return
    uv = np.array([[fr["players"][i]["u"], fr["players"][i]["v"]] for i in keep])
    X, G = hg.x_and_grad(th, uv)
    sx = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", G, cov, G), 0))
    e = X - np.array([fr["players"][i]["X"] * ori[0] for i in keep])
    ok = np.isfinite(e) & np.isfinite(sx)
    rows.extend(zip(np.abs(e[ok]), sx[ok]))


def sigma_report(rows):
    A = np.array(rows)
    e, sx = A[:, 0], A[:, 1]
    z = e / np.maximum(sx, 1e-6)
    out = dict(n=int(len(e)), z_median=float(np.median(z)), z_median_expected=0.6745,
               frac_z_lt=dict((str(t), float(np.mean(z < t))) for t in (1, 2, 3)),
               frac_expected=dict((str(t), c) for t, c in ((1, 0.6827), (2, 0.9545), (3, 0.9973))))
    from scipy.stats import spearmanr
    out["spearman"] = float(spearmanr(e, sx)[0])
    cov = []
    for q in (0.25, 0.5, 0.7, 0.8, 0.9, 1.0):
        t = np.quantile(sx, q)
        m = sx <= t
        cov.append(dict(coverage=q, sigma_max_m=float(t), med_m=float(np.median(e[m])), p95_m=float(np.percentile(e[m], 95))))
    out["gating"] = cov
    return out


def eval_scene(theta, cov, fr, sc, ori):
    """-> dict(fixed:(gap,sig), pipe:(gap,sig, same))."""
    E, uv = est_xy(theta, fr)
    if not np.isfinite(E).all():
        return None
    g = sc["goal"]
    out = {}
    a, d2 = sc["a"], sc["d2"]
    gap, sg, _, _ = hg.offside_gap(theta, cov if cov is not None else np.zeros((8, 8)), uv[a][None], uv[d2][None])
    out["fixed"] = (float(g * gap[0]), float(sg[0]))
    D = sorted(sc["D"], key=lambda i: -g * E[i, 0])
    a2 = max(sc["A"], key=lambda i: g * E[i, 0])
    d22 = D[1]
    gap2, sg2, _, _ = hg.offside_gap(theta, cov if cov is not None else np.zeros((8, 8)), uv[a2][None], uv[d22][None])
    out["pipe"] = (float(g * gap2[0]), float(sg2[0]), bool(a2 == a and d22 == d2))
    return out


# ------------------------------------------------------------------ статистики
def bin_idx(x):
    return int(np.searchsorted(BINS, abs(x), side="right") - 1)


def boot_ci(per_clip, fn, B=1000, seed=0):
    """per_clip: список объектов по клипам; fn(list)->число. Бутстрэп по клипам."""
    rng = np.random.default_rng(seed)
    C = len(per_clip)
    v = [fn([per_clip[j] for j in rng.integers(0, C, C)]) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def rate_by_bin(rows_by_clip):
    """rows_by_clip: список (n_clip_rows) массивов [bin, err]. -> (n, k) по классам и их бутстрэп."""
    C = len(rows_by_clip)
    n = np.zeros((C, len(BIN_NAMES))); k = np.zeros_like(n)
    for c, rows in enumerate(rows_by_clip):
        for b, e in rows:
            n[c, b] += 1; k[c, b] += e
    return n, k


def rate_ci(n, k, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    C = len(n)
    idx = rng.integers(0, C, (B, C))
    N, K = n[idx].sum(1), k[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = K / N
    tot = K.sum(1) / N.sum(1)
    pt = k.sum(0) / np.maximum(n.sum(0), 1)
    lo, hi = np.nanpercentile(R, [2.5, 97.5], axis=0)
    return pt, lo, hi, float(k.sum() / n.sum()), np.percentile(tot, [2.5, 97.5])


def aurc(z, err):
    o = np.argsort(-z)
    e = np.asarray(err, float)[o]
    cum = np.cumsum(e) / np.arange(1, len(e) + 1)
    return float(cum.mean())


# ------------------------------------------------------------------ главный
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/gsr_preds.json")
    ap.add_argument("--real", default="results/real.json")
    ap.add_argument("--res", default="results/results.json")
    ap.add_argument("--out", default="results/gsr.json")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--det", default="data/gsr_det.json", help="gsr_det.json (этап B)")
    ap.add_argument("--det_yolo", default="data/gsr_det_yolo.json")
    ap.add_argument("--z_abstain", type=float, default=1.0)
    a = ap.parse_args()
    d = json.load(open(a.preds))
    R = json.load(open(a.real))
    import os
    D = json.load(open(a.det)) if os.path.exists(a.det) else None
    S = json.load(open(a.res))
    _G.update(cal=R["calibrator"], conf=R["conf_thr"], names=d["keypoint_names"],
              kw=dict(sigma_sys=R["chosen"]["sigma_sys"], tau2=R["chosen"]["tau2"]))
    acc = np.array(S["acc_sigma"], float)
    names = sorted(d["clips"])
    stride = d.get("stride", 1)
    print("клипов:", len(names), " кадров:", sum(len(v) for v in d["clips"].values()), " шаг:", stride)

    t0 = time.time()
    with mp.get_context("fork").Pool(a.procs) as pool:
        fits = dict(pool.map(fit_clip, [(n, d["clips"][n]) for n in names]))
    print(f"подгонка: {time.time() - t0:.0f} с")
    ua_ms = np.array([r["ua_ms"] for n in names for r in fits[n] if "ua_ms" in r])

    tune = [n for i, n in enumerate(names) if i % 3 == 0]
    test = [n for n in names if n not in tune]
    print("клипов для подбора (ориентация, kappa):", len(tune), " для оценки:", len(test))

    # --- ориентация системы координат эталона: по UA, клипы подбора
    tu = [(fr, r["ua"][0]) for n in tune for fr, r in zip(d["clips"][n], fits[n]) if "ua" in r and fr["players"]]
    ori, ori_sc = choose_orientation(tu)
    print("ориентация эталона:", ori, ori_sc)

    # --- kappa для Калмана: сетка по клипам подбора (шаг по кадрам учитывается масштабом ускорения)
    sc_acc = acc * stride ** 2          # ускорение за кадр^2 при шаге stride (грубо)
    grid = {}
    for kap in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        v = []
        for n in tune:
            kf = run_kf(fits[n], sc_acc, kap)
            for fr, r, e in zip(d["clips"][n], fits[n], kf):
                if e is not None and fr["players"] and "ua" in r:      # критерий: усечённое (10 м) среднее |dX| на кадрах с измерением UA
                    dd = player_error(e[0], fr, ori)
                    if dd is not None:
                        v.append(np.minimum(np.abs(dd[:, 0]), 10.0))
        grid[kap] = float(np.mean(np.concatenate(v))) if v else np.inf
    kappa = min(grid, key=grid.get)
    print("kappa (по клипам подбора):", kappa, grid)

    kfs = {n: run_kf(fits[n], sc_acc, kappa) for n in names}

    # --- ошибка положения игроков и сцены (клипы оценки)
    pos = {m: [] for m in METHODS}                  # по клипам: массивы |dX|
    pos2 = {m: [] for m in METHODS}                 # |d|_2D
    comp = {m: [0, 0] for m in METHODS}             # кадров с игроками: всего / с оценкой
    rows = {m: {"fixed": [], "pipe": []} for m in METHODS}   # по клипам: списки (bin, err)
    zs = {m: {"fixed": [], "pipe": []} for m in ("ua", "ua_kf")}
    gaps_err = {m: [] for m in METHODS}
    same_id = {m: [] for m in METHODS}
    n_scene = 0
    sig_rows = []
    for n in test:
        per = {m: [] for m in METHODS}; per2 = {m: [] for m in METHODS}
        rw = {m: {"fixed": [], "pipe": []} for m in METHODS}
        for fr, r, k in zip(d["clips"][n], fits[n], kfs[n]):
            common = all(m in r for m in ("dlt", "ransac", "ua"))      # общий набор кадров для честного сравнения
            th = {m: (r[m] if (m in r and common) else None) for m in ("dlt", "ransac", "ua")}
            th["ua_kf"] = (k[0], k[1]) if (k is not None and common) else None
            th["ua_kf_ext"] = (k[0], k[1]) if k is not None else None
            if fr["players"] and "ua" in r:
                collect_sigma(r["ua"], fr, ori, sig_rows)
            sc = gt_scene(fr, ori) if fr["players"] else None
            if sc is not None:
                n_scene += 1
            for m in METHODS:
                if fr["players"]:
                    comp[m][0] += 1
                if th[m] is None:
                    continue
                if fr["players"]:
                    comp[m][1] += 1
                    dd = player_error(th[m][0], fr, ori)
                    if dd is not None:
                        per[m].append(np.abs(dd[:, 0])); per2[m].append(np.hypot(dd[:, 0], dd[:, 1]))
                if sc is None:
                    continue
                ev = eval_scene(th[m][0], th[m][1], fr, sc, ori)
                if ev is None:
                    continue
                for kind in ("fixed", "pipe"):
                    gap, sg = ev[kind][:2]
                    err = int((gap > 0) != (sc["gap"] > 0))
                    rw[m][kind].append((bin_idx(sc["gap"]), err, sc["gap"], gap, sg))
                    if m in zs:
                        zs[m][kind].append((abs(gap) / max(sg, 1e-6), err, bin_idx(sc["gap"])))
                same_id[m].append(ev["pipe"][2])
        for m in METHODS:
            pos[m].append(np.concatenate(per[m]) if per[m] else np.zeros(0))
            pos2[m].append(np.concatenate(per2[m]) if per2[m] else np.zeros(0))
            for kind in ("fixed", "pipe"):
                rows[m][kind].append(rw[m][kind])
    print("сцен офсайда по эталону (клипы оценки):", n_scene)

    out = dict(n_clips=len(names), n_test=len(test), stride=stride, orientation=list(ori), orientation_scores=ori_sc,
               kappa=kappa, kappa_grid={str(k): v for k, v in grid.items()}, n_scene=n_scene,
               ua_ms=dict(mean=float(ua_ms.mean()), p95=float(np.percentile(ua_ms, 95))) if len(ua_ms) else None,
               net_ms=d.get("net_ms"), players_ms=d.get("players_ms"), bins=BIN_NAMES, methods={})
    # общий набор: сцены, где dlt, ransac, ua оценены (по ключу в rows совпадает по числу -> считаем на общих по индексу)
    for m in METHODS:
        e = np.concatenate(pos[m]); e2 = np.concatenate(pos2[m])
        pm_ = dict(completeness=comp[m][1] / max(comp[m][0], 1), n_players=int(len(e)))
        if len(e):
            pm_["dx_med_m"] = float(np.median(e)); pm_["dx_p95_m"] = float(np.percentile(e, 95))
            pm_["dxy_med_m"] = float(np.median(e2))
            pm_["dx_med_ci"] = boot_ci(pos[m], lambda L: np.median(np.concatenate(L)) if sum(len(x) for x in L) else np.nan, B=300)
            pm_["frac_dx_lt_0.5"] = float(np.mean(e < 0.5))
        for kind in ("fixed", "pipe"):
            rr = [[(b, e_) for b, e_, *_ in c] for c in rows[m][kind]]
            nn, kk = rate_by_bin(rr)
            if nn.sum() == 0:
                continue
            pt, lo, hi, tot, tci = rate_ci(nn, kk)
            pm_[kind] = dict(n=nn.sum(0).tolist(), err=pt.tolist(), lo=np.nan_to_num(lo).tolist(), hi=np.nan_to_num(hi).tolist(),
                             total_err=tot, total_ci=tci.tolist(), n_total=int(nn.sum()))
            allr = [x for c in rows[m][kind] for x in c]
            ge = np.array([abs(x[2] - x[3]) for x in allr])
            pm_[kind]["gap_err_med_m"] = float(np.median(ge)); pm_[kind]["gap_err_p95_m"] = float(np.percentile(ge, 95))
        if m in zs:
            for kind in ("fixed", "pipe"):
                Z = np.array(zs[m][kind])
                if len(Z) == 0:
                    continue
                thr = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
                cur = []
                for t in thr:
                    sel = Z[:, 0] >= t
                    cur.append(dict(z=t, coverage=float(sel.mean()), err=float(Z[sel, 1].mean()) if sel.any() else None))
                pm_[kind + "_abstain"] = cur
                pm_[kind + "_aurc"] = aurc(Z[:, 0], Z[:, 1])
                near = Z[:, 2] <= 2          # зазор эталона < 50 см
                pm_[kind + "_abstain_near"] = [dict(z=t, coverage=float((Z[near, 0] >= t).mean()),
                                                    err=float(Z[near & (Z[:, 0] >= t), 1].mean()) if (near & (Z[:, 0] >= t)).any() else None)
                                               for t in thr]
        pm_["pipe_same_identity"] = float(np.mean(same_id[m])) if same_id[m] else None
        out["methods"][m] = pm_

    # ---------------- этап B: игроки от детектора
    DY = json.load(open(a.det_yolo)) if os.path.exists(a.det_yolo) else None
    out["sigma_X"] = sigma_report(sig_rows)
    out["stageB"] = stage_b(D, d, fits, kfs, test, ori, a.z_abstain) if D else None

    if DY is not None and out.get("stageB") is not None:
        out["stageB"]["yolo"] = stage_b_yolo(DY, d, fits, tune, test, ori, a.z_abstain)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print_summary(out)


def det_feat(p):
    """признак цвета формы: тон/насыщенность (HSV без травы) -> 3 числа"""
    h, sa, v = p["hsv"]
    ang = np.deg2rad(h * 2)
    return [sa * np.cos(ang) * .5, sa * np.sin(ang) * .5, v * .5]


def stage_b(D, d, fits, kfs, test, ori, z_abs, score=0.5):
    """Этап B: игроки найдены детектором (Keypoint R-CNN, полное разрешение). Два уровня:
      oracle - роли и команды берутся из разметки GSR по сопоставлению с найденными рамками (<30 пикселей):
               измеряется вклад ТОЛЬКО детектора (положение лодыжки, пропуски);
      full   - команды по цвету формы (k-means, k=3), вратарь = самый глубокий игрок, защищающаяся команда по
               числу игроков в зоне у ворот (offside_pipeline.build_scene): полностью автоматический конвейер.
    Метрики: доля кадров с верной парой (нападающий, предпоследний защитник) - сопоставление <30 пикселей с эталонной парой;
    ошибка знака решения; ошибка при верной паре; при отказе z < z_abs."""
    import offside_pipeline as op
    acc = {lv: {m: [] for m in ("dlt", "ransac", "ua", "ua_kf")} for lv in ("gt_fixed", "gt_pipe", "oracle", "full")}
    base = []
    for n in test:
        for fr, r, k in zip(d["clips"][n], fits[n], kfs[n]):
            dets = D["clips"][n].get(str(fr["f"]))
            if dets is None or not fr["players"]:
                continue
            if not all(m in r for m in ("dlt", "ransac", "ua")):
                continue
            sg = gt_scene(fr, ori)
            if sg is None:
                continue
            dets = [p for p in dets if p["score"] >= score]
            if len(dets) < 6:
                continue
            base.append(sg["gap"] > 0)
            F = np.array([p["foot"] for p in dets])
            P = fr["players"]
            Gp = np.array([[p["u"], p["v"]] for p in P])
            dist = np.hypot(*(F[:, None] - Gp[None]).transpose(2, 0, 1))
            j = dist.argmin(1); mt = dist.min(1) < 30
            th = {m: r[m] for m in ("dlt", "ransac", "ua")}
            th["ua_kf"] = (k[0], k[1]) if k is not None else None
            for m, t in th.items():
                if t is None:
                    continue
                cov = t[1] if t[1] is not None else np.zeros((8, 8))
                # --- игроки из разметки (те же кадры): пара зафиксирована / выбор по оценённым X
                ev = eval_scene(t[0], t[1], fr, sg, ori)
                if ev is not None:
                    gap, sgm = ev["fixed"][:2]
                    acc["gt_fixed"][m].append(dict(ok=True, err=int((gap > 0) != (sg["gap"] > 0)), z=abs(gap) / max(sgm, 1e-6), built=1))
                    gap, sgm = ev["pipe"][:2]
                    acc["gt_pipe"][m].append(dict(ok=bool(ev["pipe"][2]), err=int((gap > 0) != (sg["gap"] > 0)), z=abs(gap) / max(sgm, 1e-6), built=1))
                # --- oracle
                XY = hg.world_x_from_pixel(t[0], F)
                pers = [i for i in range(len(F)) if mt[i] and P[j[i]]["role"] in ("player", "goalkeeper") and np.isfinite(XY[i]).all()]
                teamD = P[sg["d2"]]["team"]
                Dl = [i for i in pers if P[j[i]]["team"] == teamD]
                Al = [i for i in pers if P[j[i]]["team"] not in (teamD, None) and P[j[i]]["role"] == "player"]
                if len(Dl) >= 2 and Al:
                    g = sg["goal"]
                    Dl.sort(key=lambda i: -g * XY[i, 0])
                    d2 = Dl[1]; a = max(Al, key=lambda i: g * XY[i, 0])
                    gap, sgm, _, _ = hg.offside_gap(t[0], cov, F[a][None], F[d2][None])
                    gap = float(g * gap[0])
                    ok = bool(np.hypot(*(F[a] - Gp[sg["a"]])) < 30 and np.hypot(*(F[d2] - Gp[sg["d2"]])) < 30)
                    acc["oracle"][m].append(dict(ok=ok, err=int((gap > 0) != (sg["gap"] > 0)), z=abs(gap) / max(float(sgm[0]), 1e-6), built=1))
                else:
                    acc["oracle"][m].append(dict(built=0))
                # --- full
                try:
                    sc = op.build_scene(t[0], cov, F, [det_feat(p) for p in dets])
                except Exception:
                    sc = None
                if sc is None:
                    acc["full"][m].append(dict(built=0))
                    continue
                ok = bool(np.hypot(*(F[sc["a"]] - Gp[sg["a"]])) < 30 and np.hypot(*(F[sc["d2"]] - Gp[sg["d2"]])) < 30)
                acc["full"][m].append(dict(ok=ok, err=int((sc["gap"] > 0) != (sg["gap"] > 0)), z=sc["z"], built=1,
                                           goal=int(sc["goal"] == sg["goal"])))
    res = dict(n_scenes=len(base), base_pos=float(np.mean(base)) if base else None,
               trivial_err=float(min(np.mean(base), 1 - np.mean(base))) if base else None)
    for lv in acc:
        res[lv] = {}
        for m, L in acc[lv].items():
            B = [x for x in L if x["built"]]
            if not B:
                continue
            ok = np.array([x["ok"] for x in B], bool)
            err = np.array([x["err"] for x in B], float)
            z = np.array([x["z"] for x in B])
            res[lv][m] = dict(n=len(L), built=len(B) / len(L), pair_ok=float(ok.mean()), err=float(err.mean()),
                              err_pair_ok=float(err[ok].mean()) if ok.any() else None, n_pair_ok=int(ok.sum()),
                              err_pair_wrong=float(err[~ok].mean()) if (~ok).any() else None,
                              abst_cov=float((z >= z_abs).mean()), err_after_abst=float(err[z >= z_abs].mean()) if (z >= z_abs).any() else None,
                              goal_ok=float(np.mean([x["goal"] for x in B])) if "goal" in B[0] else None)
    return res


def yolo_clip_model(DY, d, fits, nm, thr, ori):
    """Цвета двух команд клипа: k-средних (k=3) по всем людям класса «игрок» внутри поля, две крупнейшие группы - команды
    (третья - выбросы). Сторона команд (какая защищает левые ворота) берётся из разметки как метаданные матча: 1 бит на клип."""
    F = []
    for fr, r in zip(d["clips"][nm], fits[nm]):
        dets = DY["clips"][nm].get(str(fr["f"]))
        if dets is None or "ua" not in r:
            continue
        dets = [p for p in dets if p["score"] >= thr and p["cls"] == 0]
        if not dets:
            continue
        XY = hg.world_x_from_pixel(r["ua"][0], np.array([p["foot"] for p in dets]))
        ok = np.isfinite(XY).all(1) & (np.abs(XY[:, 0]) <= pm.HL + 0.5) & (np.abs(XY[:, 1]) <= pm.HW + 0.5)
        F += [det_feat(p) for p, o in zip(dets, ok) if o]
    if len(F) < 20:
        return None
    F = np.array(F, np.float32)
    cv2.setRNGSeed(0)
    _, lab, cen = cv2.kmeans(F, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3), 10, cv2.KMEANS_PP_CENTERS)
    cen = cen[np.argsort(-np.bincount(lab.ravel(), minlength=3))[:2]]
    votes = [0, 0]
    for fr in d["clips"][nm]:
        dets = DY["clips"][nm].get(str(fr["f"]))
        if dets is None or not fr["players"]:
            continue
        dets = [p for p in dets if p["score"] >= thr and p["cls"] == 0]
        if not dets:
            continue
        Gp = np.array([[p["u"], p["v"]] for p in fr["players"]]); Fo = np.array([p["foot"] for p in dets])
        dist = np.hypot(*(Fo[:, None] - Gp[None]).transpose(2, 0, 1)); j = dist.argmin(1); mt = dist.min(1) < 30
        for p, a_, m_ in zip(dets, j, mt):
            if m_ and fr["players"][a_]["role"] == "player" and fr["players"][a_]["team"] == "left":
                votes[int(np.argmin(np.linalg.norm(np.array(det_feat(p)) - cen, axis=1)))] += 1
    return cen, int(np.argmax(votes))


def yolo_scene(theta, cov, dets, cen, left, maxdist):
    """Люди: классы «игрок»/«вратарь» (судейский класс не используется - он обучается плохо); вратарь = самый глубокий человек
    у ворот (|X| >= 25 м); команды - по ближайшему цвету из двух (дальше maxdist - не команда); защищающаяся команда определяется
    стороной ворот и метаданными (левая команда защищает X<0)."""
    F = np.array([p["foot"] for p in dets])
    XY = hg.world_x_from_pixel(theta, F)
    ok = np.isfinite(XY).all(1) & (np.abs(XY[:, 0]) <= pm.HL + 0.5) & (np.abs(XY[:, 1]) <= pm.HW + 0.5)
    idx = np.where(ok)[0]
    if len(idx) < 6:
        return None
    X = XY[idx, 0]
    col = np.array([det_feat(dets[i]) for i in idx])
    dist = np.linalg.norm(col[:, None] - cen[None], axis=2)
    tm = np.where(np.argmin(dist, 1) == left, 0, 1); tm = np.where(dist.min(1) > maxdist, -1, tm)
    cand = [i for i in range(len(X)) if abs(X[i]) >= GK_X]
    if not cand:
        return None
    gk = max(cand, key=lambda i: abs(X[i]))
    g = float(np.sign(X[gk])); dep = g * X; dk = 0 if g < 0 else 1
    field = [i for i in range(len(X)) if i != gk]
    Dm = [i for i in field if tm[i] == dk] + [gk]
    Am = [i for i in field if tm[i] == 1 - dk]
    if len(Dm) < 2 or not Am:
        return None
    Dm.sort(key=lambda i: -dep[i])
    d2 = Dm[1]; a = max(Am, key=lambda i: dep[i])
    gap, sg, _, _ = hg.offside_gap(theta, cov, F[idx[a]][None], F[idx[d2]][None])
    return dict(gap=float(g * gap[0]), sig=float(sg[0]), a=int(idx[a]), d2=int(idx[d2]), goal=g)


def stage_b_yolo(DY, d, fits, tune, test, ori, z_abs):
    """Этап B с дообученным детектором людей. Параметры (порог уверенности, maxdist) выбираются по клипам подбора."""
    def collect(clips, thr, md, level):
        out = []
        for nm in clips:
            mdl = yolo_clip_model(DY, d, fits, nm, thr, ori)
            if mdl is None:
                continue
            cen, left = mdl
            for fr, r in zip(d["clips"][nm], fits[nm]):
                dets = DY["clips"][nm].get(str(fr["f"]))
                if dets is None or not fr["players"] or not all(m in r for m in ("dlt", "ransac", "ua")):
                    continue
                sg = gt_scene(fr, ori)
                if sg is None:
                    continue
                dets = [p for p in dets if p["score"] >= thr and p["cls"] <= 1]
                if len(dets) < 6:
                    continue
                th, cov = r["ua"]
                Gp = np.array([[p["u"], p["v"]] for p in fr["players"]]); P = fr["players"]
                F = np.array([p["foot"] for p in dets])
                if level == "full":
                    sc = yolo_scene(th, cov, dets, cen, left, md)
                    if sc is None:
                        out.append(dict(built=0, pos=int(sg["gap"] > 0))); continue
                    ok = bool(np.hypot(*(F[sc["a"]] - Gp[sg["a"]])) < 30 and np.hypot(*(F[sc["d2"]] - Gp[sg["d2"]])) < 30)
                    out.append(dict(built=1, pos=int(sg["gap"] > 0), ok=ok, err=int((sc["gap"] > 0) != (sg["gap"] > 0)), z=abs(sc["gap"]) / max(sc["sig"], 1e-6)))
                else:      # oracle: роли и команды из разметки по сопоставлению
                    dist = np.hypot(*(F[:, None] - Gp[None]).transpose(2, 0, 1)); j = dist.argmin(1); mt = dist.min(1) < 30
                    XY = hg.world_x_from_pixel(th, F); g = sg["goal"]; teamD = P[sg["d2"]]["team"]
                    pers = [i for i in range(len(F)) if mt[i] and P[j[i]]["role"] in ("player", "goalkeeper") and np.isfinite(XY[i]).all()]
                    Dl = [i for i in pers if P[j[i]]["team"] == teamD]
                    Al = [i for i in pers if P[j[i]]["team"] not in (teamD, None) and P[j[i]]["role"] == "player"]
                    if len(Dl) < 2 or not Al:
                        out.append(dict(built=0)); continue
                    Dl.sort(key=lambda i: -g * XY[i, 0]); d2 = Dl[1]; a = max(Al, key=lambda i: g * XY[i, 0])
                    gap, sgm, _, _ = hg.offside_gap(th, cov, F[a][None], F[d2][None]); gap = float(g * gap[0])
                    ok = bool(np.hypot(*(F[a] - Gp[sg["a"]])) < 30 and np.hypot(*(F[d2] - Gp[sg["d2"]])) < 30)
                    out.append(dict(built=1, ok=ok, err=int((gap > 0) != (sg["gap"] > 0)), z=abs(gap) / max(float(sgm[0]), 1e-6)))
        return out

    def summ(L):
        B = [x for x in L if x["built"]]
        if not B:
            return None
        ok = np.array([x["ok"] for x in B], bool); err = np.array([x["err"] for x in B], float); z = np.array([x["z"] for x in B])
        pos = float(np.mean([x["pos"] for x in L if "pos" in x])) if any("pos" in x for x in L) else None
        return dict(n=len(L), built=len(B) / len(L), pair_ok=float(ok.mean()), err=float(err.mean()), base_pos=pos,
                    err_pair_ok=float(err[ok].mean()) if ok.any() else None, n_pair_ok=int(ok.sum()),
                    abst_cov=float((z >= z_abs).mean()), err_after_abst=float(err[z >= z_abs].mean()) if (z >= z_abs).any() else None)
    grid, best = {}, None
    for thr in (0.25, 0.4):
        for md in (15, 25, 40):
            s_ = summ(collect(tune, thr, md, "full"))
            if s_:
                grid[f"{thr}/{md}"] = s_["err"]
                if best is None or s_["err"] < best[0]:
                    best = (s_["err"], thr, md)
    _, thr, md = best
    res = dict(params=dict(score=thr, maxdist=md), tune_grid=grid,
               full=summ(collect(test, thr, md, "full")), oracle=summ(collect(test, thr, md, "oracle")))
    return res


def print_summary(o):
    print("\n=== GSR: ошибка положения игроков вдоль поля (клипы оценки) ===")
    for m, v in o["methods"].items():
        if "dx_med_m" in v:
            print(f"{m:8s} полнота {v['completeness']:.2f}  |dX| мед {v['dx_med_m']:.2f} м  {v['dx_med_ci']}  p95 {v['dx_p95_m']:.2f}  <0.5м {v['frac_dx_lt_0.5']:.2f}")
    for kind in ("fixed", "pipe"):
        print(f"\n=== решения офсайда [{kind}] ошибка знака по зазору эталона, % ===", o["bins"])
        for m, v in o["methods"].items():
            if kind in v:
                q = v[kind]
                print(f"{m:8s} n={q['n']}  err%={[round(100 * x, 1) for x in q['err']]}  всего {100 * q['total_err']:.1f}% {[round(100 * x, 1) for x in q['total_ci']]}  медиана ошибки зазора {q['gap_err_med_m'] * 100:.1f} см")
    for m in ("ua", "ua_kf"):
        v = o["methods"][m]
        for kind in ("fixed", "pipe"):
            if kind + "_abstain" in v:
                print(f"\n{m} [{kind}] воздержание: AURC {v[kind + '_aurc']:.3f}")
                for r in v[kind + "_abstain"]:
                    print("   z>=%.1f покрытие %.2f ошибка %s" % (r["z"], r["coverage"], None if r["err"] is None else round(100 * r["err"], 1)))
    if o.get("stageB"):
        B = o["stageB"]
        print("\n=== этап B: игроки от детектора; сцен:", B["n_scenes"], " доля офсайдных позиций:", round(B["base_pos"], 2), " тривиальная ошибка:", round(B["trivial_err"], 2))
        for lv in ("gt_fixed", "gt_pipe", "oracle", "full"):
            for m, v in B[lv].items():
                print(lv, m, {kk: (round(x, 3) if isinstance(x, float) else x) for kk, x in v.items()})
    if o.get("stageB") and o["stageB"].get("yolo"):
        print("\n=== этап B, дообученный детектор (YOLO):", json.dumps(o["stageB"]["yolo"], ensure_ascii=False))
    print("\nσ_X:", json.dumps(o["sigma_X"], ensure_ascii=False))
    print("\nskorost UA:", o["ua_ms"], " сеть:", o["net_ms"], " игроки:", o["players_ms"])


if __name__ == "__main__":
    main()
