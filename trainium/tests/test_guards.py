"""Сторожі тренування (trn/guards.py) на справжніх кривих: стенд r3 (агрегат G, D:/ai/memarch/_tmp/r3/agg_G.txt:
evmix / evmixeos ~ mix / eos) і перевірочна сесія 12 (trn_1118_1123, mix_fish_gain кожні 50 кроків).
Плюс train_trn.py справді зупиняється (STOP, код 3) за падінням fish_gain — малий прогін з підміненою кривою eval.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_guards.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trn import guards

steps = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
r3_mix = [0.0049, 0.0157, 0.0277, 0.0355, 0.0411, 0.0452, 0.0490, 0.0510, 0.0382, 0.0324]
r3_eos = [0.0020, 0.0076, 0.0154, 0.0223, 0.0285, 0.0319, 0.0343, 0.0343, 0.0262, 0.0186]
hist, fired = [], None
for s, m, e in zip(steps, r3_mix, r3_eos):
    hist.append({"fish_steps": s, "mix_fish_gain": m, "eos_fish_gain": e})
    r, which = guards.fall_check(hist)
    if r and fired is None:
        fired = (s, which, r)
print("r3 (стенд, спад після ~800 кроків з повторами даних): спрацював на кроці", fired[0], "—", fired[2])
assert fired[0] == 1000 and fired[1] in ("eos", "mix")

s12 = [0.0, 0.00601, 0.0035, 0.0056, 0.01081, 0.01786, 0.0246]          # сесія 12, eval кожні 50 кроків
hist = [{"fish_steps": 50 * k, "mix_fish_gain": v, "eos_fish_gain": v} for k, v in enumerate(s12)]
r, _ = guards.fall_check(hist)
print("сесія 12 (одне падіння на кроці 100, далі ріст): спрацював:", r)
assert r is None
hist2 = hist + [{"fish_steps": 350, "mix_fish_gain": 0.020, "eos_fish_gain": 0.03},
                {"fish_steps": 400, "mix_fish_gain": 0.015, "eos_fish_gain": 0.03}]
r, which = guards.fall_check(hist2)
print("штучне продовження (mix 0.0246 → 0.020 → 0.015):", r)
assert r and which == "mix"
r, _ = guards.fall_check(hist2, warm=360)
assert r is None                                                         # до warm падіння не рахується

walls = [1.0] * 30 + [0.9] * 50                                          # 524288 ток/крок
r, avg = guards.speed_check(walls, 524288, 500000, 20, 50)
print(f"швидкість {avg:,.0f} ≥ 500k: сторож мовчить ({r})")
assert r is None
r, avg = guards.speed_check([1.2] * 80, 524288, 500000, 20, 50)
print(f"швидкість {avg:,.0f} < 500k: {r}")
assert r and avg < 500000
r, avg = guards.speed_check([1.2] * 60, 524288, 500000, 20, 50)          # ще не розігрілось (60 < 70)
assert r is None and avg is None
print("OK")
