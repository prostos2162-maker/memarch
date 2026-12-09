"""--unfreeze_trunk (cfg.trunk_train): бекворд стовбура в meshstep2 проти моноліту model.train_loss, 4 CPU-ядра, f32.
 (1) ті самі дані на ядрах: градієнт УСІХ ваг стовбура (rest) == моноліт; фішки/роутер — як без прапорця;
 (2) різні дані: == середнє монолітів;
 (3) без прапорця — fb без grads['rest'], dh/градієнти фішок побітово як у програмі без змін (той самий MeshStep2);
 (4) --trunk_fish_boost 0 == без boost побітово; boost>0 змінює лише grads['rest'] (фішки/роутер побітово ті самі).
Запуск: PYTHONIOENCODING=utf-8 python tests/test_trunk_bwd_mesh.py"""
import os, sys, types
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dataclasses
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
from memarch_jax import model, moe, induct
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5

W, E = 4, 8
cfg0 = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=dict(rope_read="v4", **main5.cfg_extra(remind=False)))
cfg = dataclasses.replace(cfg0, trunk_train=True)
consts, lt = bt.make_consts(cfg)
params = model.init_params(jax.random.PRNGKey(0), cfg, lt)
params["fish_moe_router"] = jax.random.normal(jax.random.PRNGKey(5), params["fish_moe_router"].shape) * 0.5
params["fish"]["up"] = jax.random.normal(jax.random.PRNGKey(6), params["fish"]["up"].shape) * 0.02   # фішки з внеском
rest = {k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}
tau = model.init_tau(cfg)
T, V = cfg.T, cfg.V


def mk(seed):
    g = np.random.default_rng(seed)
    xy = np.minimum(g.zipf(1.3, (1, T + 1)) + 4, V - 2).astype(np.int64)
    xy[0, 0] = bt.EOS; xy[0, g.integers(40, 200)] = bt.EOS
    return xy


def prep_np(xy):
    c, on, bk, src = induct.induct_raw(xy[:, :-1], V, consts["lock_bucket"])
    return dict(cand=c.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30))


mesh = ms.make_mesh(jax.devices()[:W])
from jax.sharding import PartitionSpec as P
S, R = P("x"), P()
layers = [ms.put({k: params["fish"][k] for k in ms.FKEYS}, mesh, S)]
routers = [ms.put(params["fish_moe_router"][0], mesh, R)]
rest_m, tau_m = ms.put(rest, mesh, R), ms.put(tau, mesh, R)


def mono(xy, hook=None):
    dist = None if hook is None else types.SimpleNamespace(vocab=None, exchange=moe.IDENTITY, quantile_hook=hook)
    f = lambda p: model.train_loss(p, consts, jnp.asarray(xy, jnp.int32), {k: jnp.asarray(v) for k, v in prep_np(xy).items()},
                                   tau, cfg, dist=dist)
    (l, (tn, terms, _)), g = jax.value_and_grad(f, has_aux=True)(params)
    return float(l), g, tn


def run(st, xys):
    xy = np.concatenate(xys).astype(np.int32)
    return st.forward_backward(rest_m, layers, routers, ms.put(xy, mesh, S), ms.put(prep_np(xy), mesh, S), tau_m)


def cmp_rest(gm, g0, tol, tag):
    worst = (0.0, "")
    for k in rest:
        for (pa, a), (_, b) in zip(jax.tree_util.tree_leaves_with_path(gm[k]), jax.tree_util.tree_leaves_with_path(g0[k])):
            if np.abs(np.asarray(b)).max() == 0 and np.abs(np.asarray(a)).max() == 0:
                continue
            # head: доданок inst_word (iw_rewrite) — дискретний вибір top-k конкурентів і поріг p<iw_ok; f32-шум між
            # програмою хвоста і монолітом перемикає окремі слова (без inst_word head ≤1.4e-4) → допуск ×4
            e = rel(a, b) / (4.0 if k == "head" else 1.0)
            worst = max(worst, (e, k + jax.tree_util.keystr(pa)))
            if e > 1e-5: print(f"     {k}{jax.tree_util.keystr(pa)} {e:.2e} |g| {np.abs(np.asarray(b)).max():.2e}")
    nz = sum(1 for k in rest for a in jax.tree_util.tree_leaves(gm[k]) if np.abs(np.asarray(a)).max() > 0)
    print(f"  {tag}: град. стовбура (листків з ненульовим град. {nz}) найбільша відн. різниця {worst[0]:.2e} ({worst[1]})")
    assert worst[0] < tol, worst


st_t = ms2.MeshStep2(cfg, consts, mesh)
x0 = mk(1)
l0, g0, _ = mono(x0)
fb = run(st_t, [x0] * W)
print("(1) ті самі дані")
cmp_rest(fb["grads"]["rest"], g0, 5e-4, "моноліт")
e1 = max(rel(fb["grads"]["layers"][0][k], g0["fish"][k]) for k in ms.FKEYS)
print(f"  фішки {e1:.2e}, роутер {rel(fb['grads']['routers'][0], g0['fish_moe_router'][0]):.2e}")
assert e1 < 2e-4

xs = [mk(10 + c) for c in range(W)]
fb = run(st_t, xs)
qbar = (float(fb["tau_new"][1]) - 0.9 * float(tau[1])) / 0.1
refs = [mono(x, hook=lambda q: jnp.float32(qbar)) for x in xs]
gmean = jax.tree_util.tree_map(lambda *a: sum(a) / W, *[r[1] for r in refs])
print("(2) різні дані")
cmp_rest(fb["grads"]["rest"], gmean, 1e-3, "середнє монолітів")

st0 = ms2.MeshStep2(cfg0, consts, mesh)
fb0 = run(st0, xs)
assert "rest" not in fb0["grads"]
d = max(rel(fb0["grads"]["layers"][0][k], fb["grads"]["layers"][0][k]) for k in ms.FKEYS)
print(f"(3) без прапорця: grads без rest; фішки з прапорцем проти без {d:.1e}")
assert d < 1e-5

stb0 = ms2.MeshStep2(dataclasses.replace(cfg, trunk_fish_boost=0.0), consts, mesh)
fbb0 = run(stb0, xs)
same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(fbb0["grads"]),
                                                                       jax.tree_util.tree_leaves(fb["grads"])))
stb = ms2.MeshStep2(dataclasses.replace(cfg, trunk_fish_boost=1.0), consts, mesh)
fbb = run(stb, xs)
fsame = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(
    jax.tree_util.tree_leaves((fbb["grads"]["layers"], fbb["grads"]["routers"])),
    jax.tree_util.tree_leaves((fb["grads"]["layers"], fb["grads"]["routers"]))))
de = rel(fbb["grads"]["rest"]["emb"], fb["grads"]["rest"]["emb"])
print(f"(4) boost 0 == без boost побітово: {same}; boost 1: фішки/роутер побітово ті самі {fsame}, град. emb змінився на {de:.2e}")
assert same and fsame and de > 1e-4

# (5) повний крок: 3 кроки замороженого → розморожування (2 сухі + передача 0) → 6 кроків; сухі не міняють rest
from trn.trunk_opt import TrunkOpt
icfg = dataclasses.replace(main5.icfg("f32"), lr_peak=3e-3)
stp = ms2.make_train_step2(cfg, consts, mesh, icfg, rollback=False)
xyW = np.concatenate(xs).astype(np.int32)
batch = {"xy": ms.put(xyW, mesh, S), "prep": ms.put(prep_np(xyW), mesh, S), "lr": np.float32(3e-3), "card": 1}
St = {"rest": rest_m, "layers": layers, "routers": routers, "tau": tau_m, "step": 0, "opt": stp.init_opt(layers, routers)}
ls = []
for i in range(3):                      # заморожений: grads['rest'] рахується, але стану trunk немає → стовбур стоїть
    St, m_ = stp(St, batch); ls.append(m_["loss"])
assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(St["rest"]),
                                                                       jax.tree_util.tree_leaves(rest_m)))
opt = stp.opt
tro = opt.trunk_opt(St["rest"])
small_h = {k: np.asarray(v) for k, v in jax.device_get(St["opt"]["small"]).items()}
St["opt"] = opt.unfreeze_state(St["rest"], St["opt"], tro.state_zero(jax.device_get(St["rest"]), small_h), dry_steps=2, gear=0)
r0 = St["rest"]
for i in range(2):
    St, m_ = stp(St, batch); ls.append(m_["loss"])
    assert "dry_left" in St["opt"]["trunk"] or "cols" not in St["opt"]["trunk"]
same_dry = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves(St["rest"]),
                                                                           jax.tree_util.tree_leaves(r0)))
P_ext = np.asarray(St["opt"]["small"]["gain"]).shape[-1]
for i in range(6):
    St, m_ = stp(St, batch); ls.append(m_["loss"])
moved = rel(St["rest"]["emb"], r0["emb"])
print(f"(5) крок: сухі кроки не змінили rest {same_dry}; таблиці {opt.P0} → {P_ext} стовпців (+{tro.n} стовбура); "
      f"зсув emb після 6 кроків {moved:.2e}; loss " + " ".join(f"{v:.4f}" for v in ls))
assert same_dry and P_ext == opt.P0 + tro.n and moved > 0 and np.isfinite(ls).all() and ls[-1] < ls[4]
print("OK")
