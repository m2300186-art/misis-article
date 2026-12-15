"""Готовит папку с кадрами тестовой выборки, нужными для оценки (те же кадры, что в eval_real), для PnLCalib.
  python3 make_subset.py --preds data/preds.json --img_root /content/SoccerNet --out /content/full
Создаёт /content/full/test/<кадр>.jpg и <кадр>.json (ссылками)."""
import argparse, glob, json, os
from types import SimpleNamespace
import eval_real as er

ap = argparse.ArgumentParser()
ap.add_argument("--preds", default="data/preds.json"); ap.add_argument("--img_root", default="/content/SoccerNet")
ap.add_argument("--out", default="/content/full")
a = ap.parse_args()
d = json.load(open(a.preds))
args = SimpleNamespace(min_gt=6, max_ref_sigma_m=0.30, max_ref_rms_px=3.0, ref_sigma=3.0)
items, _ = er.build_items(d, "test", args)
os.makedirs(f"{a.out}/test", exist_ok=True)
n = 0
for it in items:
    f = d["splits"]["test"][it["i"]]["file"]
    stem = os.path.splitext(os.path.basename(f))[0]
    g = glob.glob(os.path.join(a.img_root, "**", "test", "**", stem + ".jpg"), recursive=True)
    if not g:
        continue
    for ext in (".jpg", ".json"):
        src = os.path.splitext(g[0])[0] + ext
        dst = f"{a.out}/test/{stem}{ext}"
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    n += 1
print("кадров для PnLCalib:", n, "->", a.out)
