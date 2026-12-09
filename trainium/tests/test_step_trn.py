"""Повний блоковий крок з Instinct малими блоками (trn/step_trn.py) на малій моделі, CPU: 12 кроків на одному батчі
при замороженому стовбурі — втрата main падає, ваги стовбура не змінюються, фішки/роутер змінюються. Потім те саме
з фішками, розкладеними по 8 пристроях (слова їдуть до фішки): результат має збігтися побітово.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_step_trn.py [f32|bf16]"""
import os, sys
sys.argv = sys.argv[:2] if len(sys.argv) > 1 else sys.argv + ["f32"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
import test_blockstep as TB                    # та сама мала модель (і заодно паритет блоків)
from memarch_jax import instinct
from trn import step_trn, blockstep as bs

cfg = TB.CFG
icfg = instinct.InstinctCfg(lr_peak=3e-3, use_pallas=False, sr=cfg.dtype == "bf16", rel_cond=False)
batch = {"xy": TB.xy, "prep": TB.prep, "lr": jnp.float32(3e-3)}


def run(placement, layers):
    state, opt = step_trn.init_state(TB.rest, layers, TB.routers, TB.tau, cfg, icfg)
    step = step_trn.make_train_step(cfg, TB.consts, icfg, opt, placement=placement)
    losses = []
    for i in range(12):
        state, m = step(state, batch)
        losses.append(float(m["terms"]["main"]))
    return state, losses, m


rest0 = jax.tree_util.tree_map(np.asarray, TB.rest)
up0 = np.asarray(TB.layers[0][0]["up"], np.float32)
state, losses, m = run(None, TB.layers)
same = all(np.array_equal(np.asarray(a), b) for a, b in zip(jax.tree_util.tree_leaves(state["rest"]), jax.tree_util.tree_leaves(rest0)))
dup = float(np.abs(np.asarray(state["layers"][0][0]["up"], np.float32) - up0).max())
print(f"main {losses[0]:.4f} → {losses[-1]:.4f}; стовбур незмінний: {same}; max|Δup| {dup:.3e}; "
      f"фази останнього кроку {{{', '.join(f'{k} {v*1e3:.0f}мс' for k, v in m['phase_s'].items())}}}")
assert same and dup > 0 and losses[-1] < losses[0] and np.isfinite(losses).all()
devs = jax.devices()
if len(devs) >= 2:
    pl = bs.FishPlacement.spread(TB.M, TB.E, devs, "words")
    lay = [[jax.device_put(f, pl.devs[mi][e]) for e, f in enumerate(l)] for mi, l in enumerate(TB.layers)]
    st2, l2, _ = run(pl, lay)
    dmax = max(float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).max())
               for a, b in zip(jax.tree_util.tree_leaves(st2["layers"]), jax.tree_util.tree_leaves(state["layers"])))
    print(f"фішки та їх Instinct на {len(devs)} пристроях: main {l2[0]:.4f} → {l2[-1]:.4f}; max|Δваг| проти одного пристрою {dmax:.3e}")
    assert dmax == 0.0 and l2 == losses
print("OK")
