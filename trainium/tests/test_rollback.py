"""Відкатник на рівні кроку (trn/rollback.py): стрибок втрати → стан до попереднього кроку + повтор батча з меншим
кроком; повтор сам відкату не запускає; той самий вид не відхиляється двічі поспіль; до rb_warm — не діє.
Запуск: python tests/test_rollback.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from memarch_jax import instinct
from trn.rollback import Rollback

icfg = instinct.InstinctCfg(rb_warm=3)
rb = Rollback(icfg, 2)
mk = lambda v: {"layers": f"L{v}", "routers": f"R{v}", "opt": {"small": f"s{v}", "fish": f"m{v}", "router": f"r{v}"}, "step": v}
losses = [3.0, 3.0, 2.9, 2.9, 6.0, 2.9, 6.0, 6.0]      # крок 4 — стрибок; крок 6, 7 — стрибки поспіль
state, log = mk(0), []
for i, l in enumerate(losses):
    batch = {"lr": np.float32(1.0), "id": i}
    b, rep = rb.pick_batch(batch)
    out = mk(i + 1)                                    # «оновлення» цього кроку
    nxt, hit = rb.after(state, out, b, l, 0, i, rep)
    log.append((i, b["id"], float(b["lr"]), rep, hit, nxt["layers"], nxt["opt"]["small"]))
    state = nxt
for r in log:
    print(r)
# крок 4: відкат на ваги до кроку 3 (L3), таблиці Instinct — до кроку 4 (s4); крок 5 — повтор батча 3 з lr×0.5
assert log[4][4] and log[4][5] == "L3" and log[4][6] == "s4"
assert log[5][3] and log[5][1] == 3 and abs(log[5][2] - icfg.rb_lr) < 1e-9 and not log[5][4]
# крок 6 — знову стрибок, але вид щойно відхиляли (rb_cool): вчиться без відкату; крок 7 — уже можна відкотити
assert not log[6][4] and log[7][4] and log[7][5] == "L6"
print("OK")

# 06.12 (hunt1): розморожений стовбур + минуле Stefan відкочуються разом з фішками
rb = Rollback(icfg, 2)
box = {"past": "P0"}
rb.box = box
mk2 = lambda v: {"layers": f"L{v}", "routers": f"R{v}", "rest": f"W{v}",
                 "opt": {"small": f"s{v}", "fish": f"m{v}", "router": f"r{v}", "trunk": {"m": f"tm{v}", "cs": f"tc{v}"}},
                 "step": v}
state, log = mk2(0), []
for i, l in enumerate(losses):
    b, rep = rb.pick_batch({"lr": np.float32(1.0), "id": i})
    box["past"] = f"P{i + 1}"                         # крок оновив минуле
    nxt, hit = rb.after(state, mk2(i + 1), b, l, 0, i, rep)
    log.append((hit, nxt["layers"], nxt["rest"], nxt["opt"]["trunk"]["m"], box["past"]))
    state = nxt
assert log[4] == (True, "L3", "W3", "tm3", "P3"), log[4]
assert log[5][0] is False and log[5][2] == "W6"
print("OK trunk+past")
