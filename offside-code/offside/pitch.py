"""Модель футбольного поля (размеры FIFA), набор из 33 ключевых точек и линии разметки.

Система координат: начало в центре поля, x вдоль поля (длина 105 м), y поперёк (68 м), z вверх.
Метки точек заданы в системе камеры: камера всегда стоит со стороны y < 0 и смотрит в +y,
при этом +x направлен вправо. Поле симметрично относительно поворота на 180°, поэтому такая
конвенция не влияет на геометрию линии офсайда (направление атаки известно из контекста игры).
"""
import numpy as np

L, W = 105.0, 68.0
HL, HW = L / 2, W / 2
R_CIRCLE = 9.15
PEN_DEPTH, PEN_HALF = 16.5, 20.16
GOAL_DEPTH, GOAL_HALF = 5.5, 9.16
SPOT_DIST = 11.0
LINE_W = 0.12


def _build():
    names, pts = [], []

    def add(n, x, y):
        names.append(n)
        pts.append((x, y))

    add('corner_BL', -HL, -HW); add('corner_TL', -HL, HW)
    add('corner_BR', HL, -HW); add('corner_TR', HL, HW)
    add('half_B', 0, -HW); add('half_T', 0, HW); add('center', 0, 0)
    add('circ_half_B', 0, -R_CIRCLE); add('circ_half_T', 0, R_CIRCLE)
    add('circ_L', -R_CIRCLE, 0); add('circ_R', R_CIRCLE, 0)
    arc_dy = np.sqrt(R_CIRCLE ** 2 - (PEN_DEPTH - SPOT_DIST) ** 2)
    for s, tag in ((-1, 'L'), (1, 'R')):
        xg = s * HL
        add(f'pen_goal_B_{tag}', xg, -PEN_HALF); add(f'pen_goal_T_{tag}', xg, PEN_HALF)
        add(f'pen_in_B_{tag}', s * (HL - PEN_DEPTH), -PEN_HALF)
        add(f'pen_in_T_{tag}', s * (HL - PEN_DEPTH), PEN_HALF)
        add(f'goal_goal_B_{tag}', xg, -GOAL_HALF); add(f'goal_goal_T_{tag}', xg, GOAL_HALF)
        add(f'goal_in_B_{tag}', s * (HL - GOAL_DEPTH), -GOAL_HALF)
        add(f'goal_in_T_{tag}', s * (HL - GOAL_DEPTH), GOAL_HALF)
        add(f'spot_{tag}', s * (HL - SPOT_DIST), 0)
        add(f'arc_B_{tag}', s * (HL - PEN_DEPTH), -arc_dy)
        add(f'arc_T_{tag}', s * (HL - PEN_DEPTH), arc_dy)
    return names, np.array(pts, dtype=float)


KEYPOINT_NAMES, KEYPOINTS = _build()
N_KP = len(KEYPOINTS)

# перестановка меток при отражении x -> -x (допустимая аугментация: камера остаётся на стороне y<0)
FLIP_PERM = np.array([int(np.argmin(np.abs(KEYPOINTS - np.array([-x, y])).sum(1))) for x, y in KEYPOINTS])
assert np.allclose(KEYPOINTS[FLIP_PERM], KEYPOINTS * np.array([-1, 1]))

# якоря для параметризации гомографии проекциями четырёх точек поля (в пикселях)
ANCHORS = np.array([[-25.0, -15.0], [25.0, -15.0], [25.0, 15.0], [-25.0, 15.0]])


def polylines(n_arc=120):
    """Линии разметки как ломаные в мировых координатах (для рендеринга шаблона)."""
    P = []
    P.append(np.array([[-HL, -HW], [HL, -HW], [HL, HW], [-HL, HW], [-HL, -HW]]))
    P.append(np.array([[0, -HW], [0, HW]], dtype=float))
    t = np.linspace(0, 2 * np.pi, 2 * n_arc)
    P.append(np.c_[R_CIRCLE * np.cos(t), R_CIRCLE * np.sin(t)])
    th0 = np.arccos((PEN_DEPTH - SPOT_DIST) / R_CIRCLE)
    for s in (-1, 1):
        P.append(np.array([[s * HL, -PEN_HALF], [s * (HL - PEN_DEPTH), -PEN_HALF],
                           [s * (HL - PEN_DEPTH), PEN_HALF], [s * HL, PEN_HALF]]))
        P.append(np.array([[s * HL, -GOAL_HALF], [s * (HL - GOAL_DEPTH), -GOAL_HALF],
                           [s * (HL - GOAL_DEPTH), GOAL_HALF], [s * HL, GOAL_HALF]]))
        th = np.linspace(np.pi - th0, np.pi + th0, n_arc)
        P.append(np.c_[s * (HL - SPOT_DIST + R_CIRCLE * np.cos(th)), R_CIRCLE * np.sin(th)])
    return P
