"""Симуляционное исследование геометрической части (без нейросети).

Часть A (покадрово): сравнение способов оценки линии офсайда по (имитированным) детекциям ключевых точек:
  M1  cv2.findHomography, наименьшие квадраты (как в типичных туториалах)
  M2  cv2.findHomography + RANSAC(3 px)
  M3  наш RANSAC+LM, одинаковая σ для всех точек (без учёта неопределённости детектора)
  M4  наш RANSAC+LM с предсказанными σ_i детектора (предлагаемый метод)
Часть B (по видео): удержание последней оценки, EMA, фильтр Калмана (random walk / const velocity).

ВАЖНО: это симуляция с принятыми допущениями о шуме детектора (см. offside/sim.py). Она проверяет
свойства геометрического метода при известных условиях, но НЕ заменяет оценку на реальных данных.

Запуск: python scripts/sim_study.py [--quick]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from offside.camera import sample_camera, sample_sequence  # noqa: E402
from offside.homography import estimate_homography  # noqa: E402
from offside.offside_line import line_error, x_and_sigma  # noqa: E402
from offside.pitch import KEYPOINTS  # noqa: E402
from offside.sim import sample_foot_point, simulate_detections  # noqa: E402
from offside.temporal import AnchorEMA, AnchorKalman  # noqa: E402

W, Hh = 960, 540
SIG_FOOT = 2.0     # СКО положения точки касания земли (px), одинаково для всех методов
SIG_NOMINAL = 2.0  # «номинальная» σ для неинформированного метода M3
Z = {0.5: 0.674, 0.8: 1.282, 0.95: 1.960}


def cv2_h(src, dst, method):
    if len(src) < 4:
        return None
    H, _ = cv2.findHomography(src.astype(np.float64), dst.astype(np.float64), method, 3.0)
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return None
    return H / H[2, 2]


def cluster_boot(vals, groups, stat, B=400, seed=0):
    """Доверительный интервал статистики бутстрэпом по сценам/последовательностям (кластерный)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    out = []
    for _ in range(B):
        pick = rng.choice(ug, len(ug))
        out.append(stat(vals[np.concatenate([idx[g] for g in pick])]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def describe(err, groups):
    err = np.asarray(err)
    d = dict(n=int(len(err)), mean=float(err.mean()), median=float(np.median(err)),
             p90=float(np.percentile(err, 90)), p99=float(np.percentile(err, 99)),
             gt10cm=float(100 * np.mean(err > 0.10)), gt25cm=float(100 * np.mean(err > 0.25)),
             gt50cm=float(100 * np.mean(err > 0.50)))
    d['median_ci'] = cluster_boot(err, groups, np.median)
    d['mean_ci'] = cluster_boot(err, groups, np.mean)
    return d


# ------------------------------------------------------------------ Часть A
def run_single(n, sigma0, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for scene in range(n):
        cam = sample_camera(rng, W, Hh)
        p_true, xy = sample_foot_point(cam, rng, W, Hh)
        if p_true is None:
            continue
        ids, obs, sp, st, out = simulate_detections(cam, rng, W, Hh, sigma0=sigma0)
        if len(ids) < 4:
            continue
        p_obs = p_true + rng.normal(0, SIG_FOOT, 2)
        src = KEYPOINTS[ids]
        res = {}
        res['M1'] = (cv2_h(src, obs, 0), None)
        res['M2'] = (cv2_h(src, obs, cv2.RANSAC), None)
        r3 = estimate_homography(src, obs, np.full(len(ids), SIG_NOMINAL), rng=rng)
        res['M3'] = (None, None) if r3 is None else (r3['H'], r3['Sh'])
        r4 = estimate_homography(src, obs, sp, rng=rng)
        res['M4'] = (None, None) if r4 is None else (r4['H'], r4['Sh'])
        row = dict(scene=scene, n_det=len(ids), n_out=int(out.sum()))
        for m, (H, Sh) in res.items():
            if H is None:
                row[m] = None
                continue
            try:
                x0, sx = x_and_sigma(H, Sh if Sh is not None else np.zeros((8, 8)), p_obs, SIG_FOOT)
            except np.linalg.LinAlgError:
                row[m] = None
                continue
            row[m] = dict(err=x0 - xy[0], sx=sx if Sh is not None else np.nan,
                          line=line_error(H, cam.H, x0, xy[0], W, Hh))
        rows.append(row)
    return rows


def summarize_single(rows, tag, report):
    print(f'\n--- Часть A, σ0={tag} px: кадров {len(rows)} ---')
    print(f'{"метод":<6}{"успех%":>7}{"медиана":>9}{"среднее":>9}{"p90":>8}{"p99":>8}{">25см%":>8}{"линия,м":>9}')
    scenes = np.array([r['scene'] for r in rows])
    ok_all = np.array([all(r[m] is not None for m in ('M1', 'M2', 'M3', 'M4')) for r in rows])
    out = {}
    for m in ('M1', 'M2', 'M3', 'M4'):
        succ = np.array([r[m] is not None for r in rows])
        err = np.array([abs(r[m]['err']) for r, o in zip(rows, ok_all) if o])
        ln = np.array([r[m]['line'] for r, o in zip(rows, ok_all) if o])
        g = scenes[ok_all]
        d = describe(err, g)
        d['success_pct'] = float(100 * succ.mean())
        d['line_mean'] = float(np.nanmean(ln))
        out[m] = d
        print(f'{m:<6}{d["success_pct"]:>7.1f}{d["median"]:>9.3f}{d["mean"]:>9.3f}{d["p90"]:>8.3f}{d["p99"]:>8.3f}'
              f'{d["gt25cm"]:>8.1f}{d["line_mean"]:>9.3f}')
    print('(метрики по кадрам, где успешны все четыре метода; ошибка |x0_hat - x0_true| в метрах)')
    # калибровка неопределённости и избирательное предсказание (M3 vs M4)
    for m in ('M3', 'M4'):
        e = np.array([r[m]['err'] for r, o in zip(rows, ok_all) if o])
        s = np.array([r[m]['sx'] for r, o in zip(rows, ok_all) if o])
        cov = {k: float(np.mean(np.abs(e) <= z * s)) for k, z in Z.items()}
        order = np.argsort(s)
        keep = order[: int(0.9 * len(s))]
        out[m]['coverage'] = cov
        out[m]['median_sigma'] = float(np.median(s))
        out[m]['mae_at_90pct_coverage'] = float(np.mean(np.abs(e[keep])))
        out[m]['p99_at_90pct_coverage'] = float(np.percentile(np.abs(e[keep]), 99))
        print(f'{m}: покрытие интервалов 50/80/95% = '
              f'{cov[0.5]*100:.0f}/{cov[0.8]*100:.0f}/{cov[0.95]*100:.0f}%  медиана σ_x={np.median(s):.3f} м  '
              f'| отбросив 10% самых неуверенных: среднее {out[m]["mae_at_90pct_coverage"]:.3f}, '
              f'p99 {out[m]["p99_at_90pct_coverage"]:.3f}')
    report[f'single_sigma{tag}'] = out
    return rows


# ------------------------------------------------------------------ Часть B
def make_sequences(n, seed, T, sigma0, p_out=0.05):
    data = []
    for sd in range(n):
        rng = np.random.default_rng(seed + sd)
        cams = sample_sequence(rng, T=T, W=W, Hh=Hh)
        p0, xy = sample_foot_point(cams[0], rng, W, Hh)
        meas = []
        for cam in cams:
            ids, obs, sp, st, out = simulate_detections(cam, rng, W, Hh, sigma0=sigma0, p_out=p_out)
            r = estimate_homography(KEYPOINTS[ids], obs, sp, rng=rng) if len(ids) >= 4 else None
            meas.append(None if r is None else (r['H'], r['Sh']))
        data.append((cams, xy, meas, rng.random(T)))
    return data


class Hold:
    def __init__(self):
        self.H = self.S = None

    def step(self, dt, H=None, S=None):
        if H is not None:
            self.H, self.S = H, S
        return self.H, self.S


def eval_filter(data, make, drop=0.0):
    errs, groups, sigs, jit = [], [], [], []
    for si, (cams, xy, meas, u) in enumerate(data):
        f = make()
        prev = None
        for cam, m, ui in zip(cams, meas, u):
            if m is not None and ui < drop:
                m = None
            Hk, Sk = f.step(0.04, None if m is None else m[0], None if m is None else m[1])
            p = cam.project_ground(xy[None])[0][0]
            if Hk is None or not (0 <= p[0] <= W - 1 and 0 <= p[1] <= Hh - 1):
                prev = None
                continue
            x, s = x_and_sigma(Hk, Sk, p, SIG_FOOT)
            errs.append(x - xy[0]); sigs.append(s); groups.append(si)
            if prev is not None:
                jit.append(abs(x - prev))
            prev = x
    return np.array(errs), np.array(groups), np.array(sigs), np.array(jit)


def tune(val, makers, drop):
    best = {}
    for name, (grid, mk) in makers.items():
        scores = []
        for g in grid:
            e, _, _, _ = eval_filter(val, lambda: mk(g), drop)
            scores.append(np.mean(np.minimum(np.abs(e), 1.0)))  # усечённое среднее: устойчиво к хвосту
        best[name] = grid[int(np.argmin(scores))]
    return best


def run_temporal(n_val, n_test, T, sigma0, report):
    t0 = time.time()
    val = make_sequences(n_val, 1000, T, sigma0)
    test = make_sequences(n_test, 5000, T, sigma0)
    print(f'\n(последовательности сгенерированы за {time.time()-t0:.0f} с; кадров без измерения: '
          f'{100*np.mean([m is None for _,_,ms,_ in test for m in ms]):.0f}%)')
    makers = {
        'EMA': ([0.3, 0.5, 0.7, 0.85], lambda a: AnchorEMA(a)),
        'KF-rw': ([100, 300, 1000, 3000], lambda s: AnchorKalman(sigma_a=s, use_velocity=False)),
        'KF-cv': ([300, 1000, 3000, 10000], lambda s: AnchorKalman(sigma_a=s, use_velocity=True)),
    }
    for drop in (0.0, 0.2):
        best = tune(val, makers, drop)
        print(f'\n--- Часть B, σ0={sigma0}, доп. пропуски измерений {int(drop*100)}%; '
              f'гиперпараметры (валидация): {best} ---')
        print(f'{"метод":<14}{"n":>6}{"медиана":>9}{"среднее":>9}{"p90":>8}{"p99":>8}{">1м%":>7}{"дрожание":>10}{"покр95%":>9}')
        configs = {'hold-last': Hold,
                   f'EMA a={best["EMA"]}': lambda: AnchorEMA(best['EMA']),
                   f'KF-rw s={best["KF-rw"]}': lambda: AnchorKalman(sigma_a=best['KF-rw'], use_velocity=False),
                   f'KF-cv s={best["KF-cv"]}': lambda: AnchorKalman(sigma_a=best['KF-cv'], use_velocity=True)}
        rep = {}
        for name, mk in configs.items():
            e, g, s, jit = eval_filter(test, mk, drop)
            a = np.abs(e)
            d = describe(a, g)
            d['jitter'] = float(np.mean(jit))
            d['coverage95'] = float(np.mean(a <= 1.96 * s))
            d['gt1m'] = float(100 * np.mean(a > 1.0))
            rep[name] = d
            print(f'{name:<14}{d["n"]:>6}{d["median"]:>9.3f}{d["mean"]:>9.3f}{d["p90"]:>8.3f}{d["p99"]:>8.3f}'
                  f'{d["gt1m"]:>7.1f}{d["jitter"]:>10.3f}{d["coverage95"]*100:>8.0f}%')
        report[f'temporal_sigma{sigma0}_drop{drop}'] = rep
        report[f'temporal_sigma{sigma0}_drop{drop}']['hyperparams'] = {k: float(v) for k, v in best.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'results'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n_single, sig_list = (150, [1.5]) if a.quick else (500, [0.75, 1.5, 3.0])
    n_val, n_test, T = (6, 12, 60) if a.quick else (20, 60, 100)
    report, raw = {}, {}
    for s0 in sig_list:
        t0 = time.time()
        rows = run_single(n_single, s0, seed=int(s0 * 1000))
        summarize_single(rows, s0, report)
        print(f'({time.time()-t0:.0f} с)')
        raw[s0] = rows
    run_temporal(n_val, n_test, T, 2.0, report)
    with open(os.path.join(a.out, 'sim_report.json'), 'w') as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    # сырые покадровые данные части A для построения графиков
    cols = {}
    for s0, rows in raw.items():
        for m in ('M1', 'M2', 'M3', 'M4'):
            cols[f'{s0}_{m}_err'] = np.array([np.nan if r[m] is None else r[m]['err'] for r in rows])
            cols[f'{s0}_{m}_sx'] = np.array([np.nan if r[m] is None else r[m]['sx'] for r in rows])
    np.savez(os.path.join(a.out, 'sim_single_raw.npz'), **cols)
    print('\nСохранено:', os.path.abspath(a.out))


if __name__ == '__main__':
    main()
