"""Конвейер «детекции игроков -> команды -> предпоследний защитник -> нападающий -> зазор Δ ± σ_Δ -> решение/отказ».
Используется в gsr_eval.py (этап B) и в иллюстрациях. Вход - найденные игроки (точка опоры, цвет формы в Lab),
гомография theta и её ковариация cov (из UA-Offside). Мяч, момент передачи, активность игры НЕ учитываются.

Шаги: 1) отбор по полю: игрок внутри разметки; 2) цвет формы -> k-means (k=3): два крупнейших кластера - команды,
остальные - «прочие» (вратари, судьи); 3) вратарь = «прочий» с наибольшей глубиной у ворот, |X| >= GK_MIN_X
(иначе сцена не строится: без вратаря предпоследний защитник неопределён); 4) защищающаяся команда - по критерию
`defend` (число игроков команды в зоне у ворот); 5) предпоследний защитник - второй от ворот среди защитников
с вратарём; нападающий - самый выдвинутый игрок другой команды; 6) Δ = Δ_X в сторону ворот, σ_Δ из cov.
"""
from math import erf, sqrt

import cv2
import numpy as np

import homography as hg
import pitch_model as pm

GK_MIN_X = 25.0
ZONE_DEPTH = 27.5          # зона у ворот: глубина (g*X) не меньше, м


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def cluster_teams(colors, seed=0):
    C = np.asarray(colors, np.float32)
    cv2.setRNGSeed(seed)
    _, lab, _ = cv2.kmeans(C, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3), 8, cv2.KMEANS_PP_CENTERS)
    lab = lab.ravel()
    order = np.argsort(-np.bincount(lab, minlength=3))
    t = np.full(len(C), -1)
    t[lab == order[0]] = 0
    t[lab == order[1]] = 1
    return t


def build_scene(theta, cov, foot, colors, defend="zone", margin=0.5, gk_mode="deepest"):
    foot = np.asarray(foot, float)
    XY = hg.world_x_from_pixel(theta, foot)
    ok = np.isfinite(XY).all(1) & (np.abs(XY[:, 0]) <= pm.HL + margin) & (np.abs(XY[:, 1]) <= pm.HW + margin)
    idx = np.where(ok)[0]
    if len(idx) < 6:
        return None
    X = XY[idx, 0]
    t = cluster_teams([colors[i] for i in idx])
    if gk_mode == "rest":
        cand = [i for i in np.where(t < 0)[0] if abs(X[i]) >= GK_MIN_X]
    else:                                   # вратарь = самый глубокий у ворот игрок (любой цвет формы)
        cand = [i for i in range(len(X)) if abs(X[i]) >= GK_MIN_X]
    if not cand:
        return None
    gk = max(cand, key=lambda i: abs(X[i]))
    g = float(np.sign(X[gk]))
    dep = g * X
    t = t.copy(); t[gk] = -1
    T = [np.where(t == k)[0] for k in (0, 1)]
    if min(len(T[0]), len(T[1])) < 2:
        return None
    if defend == "zone":
        sc = [np.sum(dep[T[k]] >= ZONE_DEPTH) for k in (0, 1)]
        if sc[0] == sc[1]:
            sc = [np.mean(dep[T[k]]) for k in (0, 1)]
        dk = int(np.argmax(sc))
    else:
        dk = int(np.argmax([np.mean(dep[T[k]]) for k in (0, 1)]))
    Dm = list(T[dk]) + [gk]
    Am = list(T[1 - dk])
    Dm.sort(key=lambda i: -dep[i])
    d2 = Dm[1]
    a = max(Am, key=lambda i: dep[i])
    gap, sg, _, _ = hg.offside_gap(theta, cov, foot[idx[a]][None], foot[idx[d2]][None])
    gap = float(g * gap[0]); sg = float(sg[0])
    return dict(goal=g, a=int(idx[a]), d2=int(idx[d2]), gk=int(idx[gk]), gap=gap, sig=sg,
                z=abs(gap) / max(sg, 1e-9), p_off=Phi(gap / max(sg, 1e-9)), team=t, idx=idx, dk=dk)
