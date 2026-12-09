"""Крок на сітці ядер (trn/meshstep.py) проти моноліту, 4 CPU-пристрої, 8 фішок (2 на ядро), f32.
 (1) ті самі дані на всіх ядрах: loss і градієнти фішок/роутера == model.train_loss (рівно моноліт);
 (2) різні дані на ядрах: loss == середнє монолітів (зі спільним порогом якорів), градієнти == середнє градієнтів;
 (3) повний крок з Instinct на сітці == крок на одному пристрої (step_trn) при однакових даних; далі 6 кроків: main падає.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_meshstep.py"""
import os, sys, types
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import PartitionSpec as P
jax.config.update("jax_default_matmul_precision", "highest")
from memarch_jax import model, moe, instinct
from trn import bench_trn as bt, meshstep as ms, blockstep as bs, step_trn

W, E = 4, 8
cfg = bt.make_cfg("small", 1, 0, 1, E, dtype="f32")
consts, lt = bt.make_consts(cfg)
params = model.init_params(jax.random.PRNGKey(0), cfg, lt)
params["fish_moe_router"] = jax.random.normal(jax.random.PRNGKey(5), params["fish_moe_router"].shape) * 0.5
rest = {k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}
tau = model.init_tau(cfg)
T, V = cfg.T, cfg.V


def mk(seed):
    g = np.random.default_rng(seed)
    xy = np.minimum(g.zipf(1.3, (1, T + 1)) + 4, V - 2).astype(np.int64)
    xy[0, 0] = bt.EOS; xy[0, g.integers(40, 200)] = bt.EOS
    return xy


def prep_np(xy):
    from memarch_jax import induct
    c, on, bk, src = induct.induct_raw(xy[:, :-1], V, consts["lock_bucket"])
    return dict(cand=c.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))


rel = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max() / (np.abs(np.asarray(b, np.float64)).max() + 1e-30))
mesh = ms.make_mesh(jax.devices()[:W])
st = ms.MeshStep(cfg, consts, mesh)
S, R = P("x"), P()
layers = [ms.put({k: params["fish"][k] for k in ms.FKEYS}, mesh, S)]
routers = [ms.put(params["fish_moe_router"][0], mesh, R)]
rest_m, tau_m = ms.put(rest, mesh, R), ms.put(tau, mesh, R)


def mono(xy, hook=None):
    dist = None if hook is None else types.SimpleNamespace(vocab=None, exchange=moe.IDENTITY, quantile_hook=hook)
    f = lambda p: model.train_loss(p, consts, jnp.asarray(xy, jnp.int32), {k: jnp.asarray(v) for k, v in prep_np(xy).items()}, tau, cfg, dist=dist)
    (l, (tn, terms, _)), g = jax.value_and_grad(f, has_aux=True)(params)
    return float(l), g, tn


def mesh_run(xys):
    xy = np.concatenate(xys).astype(np.int32)
    pr = prep_np(xy)
    return st.loss_and_grads(rest_m, layers, routers, ms.put(xy, mesh, S), ms.put(pr, mesh, S), tau_m)


# (1) ті самі дані
x0 = mk(1)
l0, g0, tn0 = mono(x0)
loss, (tau_new, terms, stats), gr, sit, _ = mesh_run([x0] * W)
e1 = max(rel(gr["layers"][0][k], g0["fish"][k]) for k in ms.FKEYS)
e2 = rel(gr["routers"][0], g0["fish_moe_router"][0])
print(f"(1) ті самі дані: loss сітка {float(loss):.6f} моноліт {l0:.6f}; відн. різниця град. фішок {e1:.2e}, роутера {e2:.2e}, tau {rel(tau_new, tn0):.1e}")
assert abs(float(loss) - l0) < 2e-5 * abs(l0) and e1 < 2e-4 and e2 < 2e-4 and rel(tau_new, tn0) < 1e-6
# (2) різні дані
xs = [mk(10 + c) for c in range(W)]
loss, (tau_new, terms, stats), gr, sit, _ = mesh_run(xs)
qbar = (float(tau_new[1]) - 0.9 * float(tau[1])) / 0.1
refs = [mono(x, hook=lambda q: jnp.float32(qbar)) for x in xs]
lm = float(np.mean([r[0] for r in refs]))
gm = jax.tree_util.tree_map(lambda *a: sum(a) / W, *[r[1] for r in refs])
e1 = max(rel(gr["layers"][0][k], gm["fish"][k]) for k in ms.FKEYS)
e2 = rel(gr["routers"][0], gm["fish_moe_router"][0])
print(f"(2) різні дані: loss сітка {float(loss):.6f} середнє монолітів {lm:.6f}; град. фішок {e1:.2e}, роутера {e2:.2e}")
assert abs(float(loss) - lm) < 5e-5 * abs(lm) and e1 < 5e-4 and e2 < 5e-4
# (3) повний крок з Instinct: сітка == один пристрій (ті самі дані на всіх ядрах)
import dataclasses
from trn import main5
icfg = dataclasses.replace(main5.icfg("f32"), lr_peak=3e-3)      # набір головного прогону (snr, коробка, картки, …)
step = ms.make_train_step(cfg, consts, mesh, icfg)
state = {"rest": rest_m, "layers": layers, "routers": routers, "tau": tau_m, "step": 0, "opt": step.init_opt(layers, routers)}
xyW = np.concatenate([x0] * W).astype(np.int32)
batch = {"xy": ms.put(xyW, mesh, S), "prep": ms.put(prep_np(xyW), mesh, S), "lr": np.float32(3e-3)}
state, m = step(state, batch)
r1, l1, w1 = bs.split_params(params, cfg)
s1, o1 = step_trn.init_state(r1, l1, w1, tau, cfg, icfg)
st1 = step_trn.make_train_step(cfg, consts, icfg, o1)
s1, m1 = st1(s1, {"xy": jnp.asarray(x0, jnp.int32), "prep": {k: jnp.asarray(v) for k, v in prep_np(x0).items()}, "lr": np.float32(3e-3)})
e = max(rel(np.asarray(state["layers"][0][k])[f], s1["layers"][0][f][k]) for k in ms.FKEYS for f in range(E))
er = rel(state["routers"][0], s1["routers"][0])
print(f"(3) крок з Instinct: ваги фішок сітка проти одного пристрою {e:.2e}, роутер {er:.2e}; фази {{{', '.join(f'{k} {v*1e3:.0f}мс' for k, v in m['phase_s'].items())}}}")
assert e < 1e-5 and er < 1e-5
ls = [float(m["terms"]["main"])]
for i in range(6):
    state, m = step(state, batch)
    ls.append(float(m["terms"]["main"]))
print(f"    7 кроків на сітці: main {ls[0]:.4f} → {ls[-1]:.4f}; норми град. фішок (E,3) {np.asarray(m['gnorm_fish'][0]).shape}")
assert ls[-1] < ls[0] and np.isfinite(ls).all()
print("OK")
