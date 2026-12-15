"""Рисунки для раздела GSR по results/gsr.json (палитра Окабе-Ито, как в make_figures.py)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

G = json.load(open("results/gsr.json"))
C = {"dlt": "#999999", "ransac": "#E69F00", "ua": "#009E73", "ua_kf": "#D55E00"}
LBL = {"dlt": "DLT", "ransac": "RANSAC", "ua": "UA-Offside", "ua_kf": "UA-Offside + KF"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})
OUT = "article"

# --- 1. σ_X: калибровка и отбор по неопределённости
S = G["sigma_X"]
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
cov = [r["coverage"] * 100 for r in S["gating"]]
axs[0].plot(cov, [r["med_m"] for r in S["gating"]], "o-", color=C["ua"], label="медиана")
axs[0].plot(cov, [r["p95_m"] for r in S["gating"]], "s--", color=C["ua"], alpha=.6, label="95-й процентиль")
axs[0].set_xlabel("доля игроков с наименьшей σ_X, %"); axs[0].set_ylabel("|ошибка X игрока|, м")
axs[0].set_yscale("log"); axs[0].legend(frameon=False, fontsize=8)
axs[0].set_title("Отбор по σ_X: ошибка положения игрока", fontsize=10)
ks = ["1", "2", "3"]
x = np.arange(3); w = .38
axs[1].bar(x - w / 2, [S["frac_expected"][k] * 100 for k in ks], w, color="#BBBBBB", label="ожидается для N(0, 1)")
axs[1].bar(x + w / 2, [S["frac_z_lt"][k] * 100 for k in ks], w, color=C["ua"], label="наблюдается")
axs[1].set_xticks(x); axs[1].set_xticklabels(["z < 1", "z < 2", "z < 3"]); axs[1].set_ylim(50, 102)
axs[1].set_ylabel("доля игроков, %"); axs[1].legend(frameon=False, fontsize=8, loc="upper left")
axs[1].set_title("Калибровка: z = |ошибка X| / σ_X", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_gsr_sigma.png", dpi=200); plt.close(fig)

# --- 2. ошибка решения по зазору эталона (пара зафиксирована)
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ms = ["dlt", "ransac", "ua", "ua_kf"]
nb = len(G["bins"]); w = .2
for i, m in enumerate(ms):
    q = G["methods"][m]["fixed"]
    e = np.array(q["err"]) * 100
    lo = e - np.array(q["lo"]) * 100; hi = np.array(q["hi"]) * 100 - e
    ax.bar(np.arange(nb) + (i - 1.5) * w, e, w, yerr=[np.maximum(lo, 0), np.maximum(hi, 0)], color=C[m], label=LBL[m], capsize=1.5, error_kw=dict(lw=.7))
ax.set_xticks(range(nb)); ax.set_xticklabels([b + " см" for b in G["bins"]])
ax.set_xlabel("зазор по эталону |Δ|"); ax.set_ylabel("ошибка знака решения, %")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_gsr_decisions.png", dpi=200); plt.close(fig)

# --- 3. бюджет ошибок
B = G["stageB"]; Y = B["yolo"]
lv = [(B["gt_fixed"]["ua"]["err"], "Игроки из разметки,\nпара задана", "#009E73"),
      (B["gt_pipe"]["ua"]["err"], "Игроки из разметки,\nпару выбирает конвейер", "#009E73"),
      (Y["oracle"]["err"], "Люди найдены YOLO (дообучен),\nроли и команды из разметки", "#E69F00"),
      (B["oracle"]["ua"]["err"], "Люди найдены Keypoint R-CNN,\nроли и команды из разметки", "#E69F00"),
      (Y["full"]["err"], "Автоматически: YOLO + цвет формы\n(сторона команд задана метаданными)", "#D55E00"),
      (B["full"]["ua"]["err"], "Автоматически: Keypoint R-CNN,\nцвет формы и эвристики", "#D55E00")]
fig, ax = plt.subplots(figsize=(8.8, 4.4))
ax.barh(range(len(lv)), [v * 100 for v, _, _ in lv], color=[c for _, _, c in lv])
ax.axvline(B["trivial_err"] * 100, color="k", ls="--", lw=1); ax.text(B["trivial_err"] * 100 + .6, len(lv) - .45, "ответ «не офсайд» всегда", fontsize=8)
for i, (v, _, _) in enumerate(lv):
    ax.text(v * 100 + .5, i, f"{v * 100:.1f}%", va="center", fontsize=9)
ax.set_yticks(range(len(lv))); ax.set_yticklabels([l for _, l, _ in lv], fontsize=8); ax.invert_yaxis()
ax.set_xlabel("ошибка знака решения (UA-Offside), %"); ax.set_xlim(0, 40)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_gsr_budget.png", dpi=200); plt.close(fig)
print("ok")
