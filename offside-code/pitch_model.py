"""Геометрическая модель футбольного поля (FIFA, 105 x 68 м).

Система координат поля: начало в центре, ось X вдоль длины (к воротам),
ось Y вдоль ширины, единицы - метры. Линия офсайда - прямая X = const.
"""
import numpy as np

L, W = 105.0, 68.0
HL, HW = L / 2, W / 2
R_CIRCLE = 9.15
PEN_D, PEN_HW = 16.5, 20.16      # глубина и полуширина штрафной
GA_D, GA_HW = 5.5, 9.16          # вратарская
PEN_SPOT = 11.0


def _build_keypoints():
    pts, names = [], []

    def add(name, x, y):
        names.append(name)
        pts.append((x, y))

    for sx, tx in ((-1, "L"), (1, "R")):
        for sy, ty in ((-1, "N"), (1, "F")):     # N - ближняя (Y<0), F - дальняя
            add(f"corner_{tx}{ty}", sx * HL, sy * HW)
    add("halfway_N", 0, -HW)
    add("halfway_F", 0, HW)
    add("center", 0, 0)
    add("circle_N", 0, -R_CIRCLE)
    add("circle_F", 0, R_CIRCLE)
    add("circle_L", -R_CIRCLE, 0)
    add("circle_R", R_CIRCLE, 0)
    for sx, tx in ((-1, "L"), (1, "R")):
        for sy, ty in ((-1, "N"), (1, "F")):
            add(f"pen_goalline_{tx}{ty}", sx * HL, sy * PEN_HW)
            add(f"pen_corner_{tx}{ty}", sx * (HL - PEN_D), sy * PEN_HW)
            add(f"ga_goalline_{tx}{ty}", sx * HL, sy * GA_HW)
            add(f"ga_corner_{tx}{ty}", sx * (HL - GA_D), sy * GA_HW)
        add(f"pen_spot_{tx}", sx * (HL - PEN_SPOT), 0)
        dy = np.sqrt(R_CIRCLE ** 2 - (PEN_D - PEN_SPOT) ** 2)
        for sy, ty in ((-1, "N"), (1, "F")):
            add(f"arc_{tx}{ty}", sx * (HL - PEN_D), sy * dy)
    return names, np.array(pts, dtype=float)


KP_NAMES, KP_WORLD = _build_keypoints()
N_KP = len(KP_NAMES)          # 33


def _mirror_index(fx, fy):
    idx = np.zeros(N_KP, dtype=int)
    for i, (x, y) in enumerate(KP_WORLD):
        j = np.argmin(np.hypot(KP_WORLD[:, 0] - fx * x, KP_WORLD[:, 1] - fy * y))
        idx[i] = j
    return idx


# индексы симметричных точек: зеркало по X, по Y и поворот на 180 градусов
MIRROR_X = _mirror_index(-1, 1)
MIRROR_Y = _mirror_index(1, -1)
MIRROR_XY = _mirror_index(-1, -1)


def _circle(cx, cy, r, a0=0.0, a1=2 * np.pi, n=90):
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def pitch_polylines():
    """Список ломаных (в координатах поля), из которых состоит разметка."""
    P = []
    P.append(np.array([[-HL, -HW], [HL, -HW], [HL, HW], [-HL, HW], [-HL, -HW]]))
    P.append(np.array([[0, -HW], [0, HW]]))
    P.append(_circle(0, 0, R_CIRCLE))
    for s in (-1, 1):
        P.append(np.array([[s * HL, -PEN_HW], [s * (HL - PEN_D), -PEN_HW],
                           [s * (HL - PEN_D), PEN_HW], [s * HL, PEN_HW]]))
        P.append(np.array([[s * HL, -GA_HW], [s * (HL - GA_D), -GA_HW],
                           [s * (HL - GA_D), GA_HW], [s * HL, GA_HW]]))
        cx = s * (HL - PEN_SPOT)
        a_lim = np.arccos((PEN_D - PEN_SPOT) / R_CIRCLE)
        if s == 1:      # дуга смотрит к центру поля (в сторону -X)
            P.append(_circle(cx, 0, R_CIRCLE, np.pi - a_lim, np.pi + a_lim, 40))
        else:
            P.append(_circle(cx, 0, R_CIRCLE, -a_lim, a_lim, 40))
    return P


def pitch_spots():
    return np.array([[0, 0], [HL - PEN_SPOT, 0], [-(HL - PEN_SPOT), 0]])


if __name__ == "__main__":
    print(N_KP, "ключевых точек")
    for n, p in zip(KP_NAMES, KP_WORLD):
        print(f"{n:18s} {p[0]:8.2f} {p[1]:8.2f}")
    # самопроверка: точки дуги лежат на окружности вокруг пенальти-точки
    i = KP_NAMES.index("arc_RN"); j = KP_NAMES.index("pen_spot_R")
    assert abs(np.hypot(*(KP_WORLD[i] - KP_WORLD[j])) - R_CIRCLE) < 1e-9
    assert (MIRROR_X[MIRROR_X] == np.arange(N_KP)).all()
