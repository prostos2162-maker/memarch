"""meshstep2 (сесія 10) проти моноліту і проти meshstep (сесія 9), 4 CPU-пристрої, 8 фішок (2 на ядро), f32.
 (1) ті самі дані на всіх ядрах: loss і градієнти фішок/роутера == model.train_loss;
 (2) різні дані: loss == середнє монолітів, градієнти == середнє;
 (3) повний крок з Instinct (набір main5): ваги/роутер/таблиці після 1 кроку == meshstep.make_train_step (сесія 9)
     і == step_trn на одному пристрої; далі 6 кроків — main падає; відкатник працює.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_meshstep2.py"""
import os, sys, types, dataclasses
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import PartitionSpec as P
jax.config.update("jax_default_matmul_precision", "highest")
from memarch_jax import model, moe
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5

W, E = 4, 8
cfg = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=dict(rope_read="v4", **main5.cfg_extra(remind=False)))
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
S, R = P("x"), P()
layers = [ms.put({k: params["fish"][k] for k in ms.FKEYS}, mesh, S)]
routers = [ms.put(params["fish_moe_router"][0], mesh, R)]
rest_m, tau_m = ms.put(rest, mesh, R), ms.put(tau, mesh, R)
st2 = ms2.MeshStep2(cfg, consts, mesh)


def mono(xy, hook=None):
    dist = None if hook is None else types.SimpleNamespace(vocab=None, exchange=moe.IDENTITY, quantile_hook=hook)
    f = lambda p: model.train_loss(p, consts, jnp.asarray(xy, jnp.int32), {k: jnp.asarray(v) for k, v in prep_np(xy).items()}, tau, cfg, dist=dist)
    (l, (tn, terms, _)), g = jax.value_and_grad(f, has_aux=True)(params)
    return float(l), g, tn


def mesh_run(xys):
    xy = np.concatenate(xys).astype(np.int32)
    fb = st2.forward_backward(rest_m, layers, routers, ms.put(xy, mesh, S), ms.put(prep_np(xy), mesh, S), tau_m)
    loss, terms, stats, sit = st2.unpack_logs(np.asarray(fb["tvec"]), np.asarray(fb["rvec"]), [np.asarray(a) for a in fb["avs"]],
                                              [np.asarray(l) for l in fb["loads"]])
    return loss, fb, terms


x0 = mk(1)
l0, g0, tn0 = mono(x0)
loss, fb, terms = mesh_run([x0] * W)
gr = fb["grads"]
e1 = max(rel(gr["layers"][0][k], g0["fish"][k]) for k in ms.FKEYS)
e2 = rel(gr["routers"][0], g0["fish_moe_router"][0])
print(f"(1) ті самі дані: loss {loss:.6f} моноліт {l0:.6f}; град. фішок {e1:.2e}, роутера {e2:.2e}, tau {rel(fb['tau_new'], tn0):.1e}")
assert abs(loss - l0) < 2e-5 * abs(l0) and e1 < 2e-4 and e2 < 2e-4 and rel(fb["tau_new"], tn0) < 1e-6
gn = np.asarray(fb["gnorm"][0])
gref = np.stack([np.sqrt((np.asarray(gr["layers"][0][k], np.float64).reshape(E, -1) ** 2).sum(1)) for k in ms.FKEYS], 1)
assert rel(gn, gref) < 1e-5, rel(gn, gref)

xs = [mk(10 + c) for c in range(W)]
loss, fb, terms = mesh_run(xs)
gr = fb["grads"]
qbar = (float(fb["tau_new"][1]) - 0.9 * float(tau[1])) / 0.1
refs = [mono(x, hook=lambda q: jnp.float32(qbar)) for x in xs]
lm = float(np.mean([r[0] for r in refs]))
gm = jax.tree_util.tree_map(lambda *a: sum(a) / W, *[r[1] for r in refs])
e1 = max(rel(gr["layers"][0][k], gm["fish"][k]) for k in ms.FKEYS)
e2 = rel(gr["routers"][0], gm["fish_moe_router"][0])
print(f"(2) різні дані: loss {loss:.6f} середнє монолітів {lm:.6f}; град. фішок {e1:.2e}, роутера {e2:.2e}")
assert abs(loss - lm) < 5e-5 * abs(lm) and e1 < 5e-4 and e2 < 5e-4

# (3) повний крок з Instinct: meshstep2 == meshstep (сесія 9) на різних даних, 3 кроки поспіль
icfg = dataclasses.replace(main5.icfg("f32"), lr_peak=3e-3)
s_old = ms.make_train_step(cfg, consts, mesh, icfg, rollback=True)
s_new = ms2.make_train_step2(cfg, consts, mesh, icfg, rollback=True, timing=True)
mk_state = lambda s: {"rest": rest_m, "layers": layers, "routers": routers, "tau": tau_m, "step": 0,
                      "opt": s.init_opt(layers, routers)}
A, B = mk_state(s_old), mk_state(s_new)
xyW = np.concatenate(xs).astype(np.int32)
batch = {"xy": ms.put(xyW, mesh, S), "prep": ms.put(prep_np(xyW), mesh, S), "lr": np.float32(3e-3), "card": 1}
for i in range(3):
    A, ma = s_old(A, batch)
    B, mb = s_new(B, batch)
    e = max(rel(B["layers"][0][k], A["layers"][0][k]) for k in ms.FKEYS)
    er = rel(B["routers"][0], A["routers"][0])
    sm_a, sm_b = A["opt"]["small"], {k: np.asarray(v) for k, v in B["opt"]["small"].items()}
    et = max(rel(sm_b[k], sm_a[k]) for k in sm_a if np.asarray(sm_a[k]).dtype.kind == "f")
    ei = all(np.array_equal(sm_b[k], np.asarray(sm_a[k])) for k in sm_a if np.asarray(sm_a[k]).dtype.kind in "iub")
    print(f"(3) крок {i}: loss стара {float(ma['loss']):.6f} нова {mb['loss']:.6f}; ваги фішок {e:.1e}, роутер {er:.1e}, "
          f"таблиці f32 {et:.1e}, цілі/булеві однакові {ei}; фази {{{', '.join(f'{k} {v*1e3:.0f}мс' for k, v in mb['phase_s'].items())}}}")
    assert abs(float(ma["loss"]) - mb["loss"]) < 5e-5 * abs(mb["loss"]) and e < 1e-4 and er < 1e-4 and et < 1e-4 and ei
lg = s_new.logs(mb)
print("    логи:", {k: round(v, 4) for k, v in lg["terms"].items()}, "статистик", len(lg["stats"]))
ls = [mb["loss"]]
for i in range(5):
    B, mb = s_new(B, batch)
    ls.append(mb["loss"])
print(f"    8 кроків meshstep2: loss {ls[0]:.4f} → {ls[-1]:.4f}; відкатів {mb['rollback']['hits']}")
assert ls[-1] < ls[0] and np.isfinite(ls).all()
print("OK")
