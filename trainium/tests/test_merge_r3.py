"""Злиття 18.11 у кроці trn (trn/meshstep2.py) проти моноліту model.train_loss (той самий код, що memarch_jax r3):
 (1) fish_out_cap 1.5 / p 2 / ref mid з межею capr > 0: loss і градієнти фішок/роутера == моноліт; Σrms·wn, Σwn == моноліт;
 (2) --mix_ctx з ненульовим mix_u: loss і градієнт mix_u == моноліт; mix_u = 0 → побітово як без --mix_ctx;
 (3) повний крок (Instinct main5 + lr_mul/gear_cap r3): EMA межі capr' == формула train_tpu.capr_update; mix_u змінюється;
 (4) B=2 з циклом по рядках (row_loop, варіант t1f: трос v5 + швидка увага стовбура) == B=2 без циклу: втрата,
     градієнти фішок/роутера/mix_u, tau — до округлення f32; eval з фішками й без.
4 CPU-пристрої, 8 фішок, f32. Запуск: PYTHONIOENCODING=utf-8 python tests/test_merge_r3.py"""
import os, sys, dataclasses
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import PartitionSpec as P
jax.config.update("jax_default_matmul_precision", "highest")
from memarch_jax import model, induct
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2

W, E = 4, 8
R3 = dict(fish_out_cap=1.5, fish_out_cap_p=2.0, fish_out_cap_ref="mid")
base_extra = dict(rope_read="v4", **main5.cfg_extra(remind=False))
cfg0 = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=base_extra)
consts, lt = bt.make_consts(cfg0)
params = model.init_params(jax.random.PRNGKey(0), cfg0, lt)
params["fish_moe_router"] = jax.random.normal(jax.random.PRNGKey(5), params["fish_moe_router"].shape) * 0.5
params["fish"]["down"] = params["fish"]["down"] * 30.0            # помітна дельта фішок (межа має що різати)
rest = {k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}
tau = model.init_tau(cfg0)
T, V, d = cfg0.T, cfg0.V, cfg0.d
EOS = bt.EOS


def mk(seed, bos):
    g = np.random.default_rng(seed)
    xy = np.minimum(g.zipf(1.3, (1, T + 1)) + 4, V - 2).astype(np.int64)
    xy[0, g.integers(40, 200)] = EOS
    if bos:
        xy[0, 0] = EOS                                             # рядок від EOS (ref="mid" його не бере в середнє)
    return xy


def prep_np(xy):
    c, on, bk, src = induct.induct_raw(xy[:, :-1], V, consts["lock_bucket"])
    return dict(cand=c.astype(np.int32), on=np.asarray(on), bk=bk.astype(np.int32), src=src.astype(np.int32))


rel = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max() / (np.abs(np.asarray(b, np.float64)).max() + 1e-30))
mesh = ms.make_mesh(jax.devices()[:W])
S, R = P("x"), P()
layers = [ms.put({k: params["fish"][k] for k in ms.FKEYS}, mesh, S)]
routers = [ms.put(params["fish_moe_router"][0], mesh, R)]
tau_m = ms.put(tau, mesh, R)


def mono(cfg, xy, p_extra=None, capr=None):
    pr = {k: jnp.asarray(v) for k, v in prep_np(xy).items()}
    if capr is not None:
        pr["fish_capr"] = jnp.full((xy.shape[0], 1), capr, jnp.float32)
    pp = dict(params, **(p_extra or {}))
    f = lambda p: model.train_loss(p, consts, jnp.asarray(xy, jnp.int32), pr, tau, cfg)
    (l, (tn, terms, st)), g = jax.value_and_grad(f, has_aux=True)(pp)
    return float(l), g, st


def mesh_fb(cfg, xs, capr=0.0, mix_u=None, rest_=None):
    st2 = ms2.MeshStep2(cfg, consts, mesh)
    xy = np.concatenate(xs).astype(np.int32)
    cp = [ms.put(np.asarray([capr], np.float32), mesh, R)]
    mu = None if mix_u is None else ms.put(np.asarray(mix_u, np.float32), mesh, R)
    fb = st2.forward_backward(ms.put(rest_ or rest, mesh, R), layers, routers, ms.put(xy, mesh, S),
                              ms.put(prep_np(xy), mesh, S), tau_m, capr=cp, mix_u=mu)
    loss, terms, stats, sit = st2.unpack_logs(np.asarray(fb["tvec"]), np.asarray(fb["rvec"]), [np.asarray(a) for a in fb["avs"]],
                                              [np.asarray(l) for l in fb["loads"]])
    return st2, loss, fb, stats


# ---------------------------------------------------------------- (1) межа дельти фішок
cfg_c = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=dict(base_extra, **R3))
x_mid, x_bos = mk(1, False), mk(2, True)
_, _, st0 = mono(cfg_c, x_mid)                                     # середнє rms дельти без межі → межа = 0.6 середнього
capr = float(st0["fish_dr"][0]) * 0.6
for tag, x in (("рядок з середини", x_mid), ("рядок від EOS", x_bos)):
    l0, g0, stm = mono(cfg_c, x, capr=capr)
    _, loss, fb, stats = mesh_fb(cfg_c, [x] * W, capr=capr)
    gr = fb["grads"]
    e1 = max(rel(gr["layers"][0][k], g0["fish"][k]) for k in ms.FKEYS)
    e2 = rel(gr["routers"][0], g0["fish_moe_router"][0])
    av = np.asarray(fb["avs"][0]).reshape(-1, 3)
    en = abs(av[0, 1] - float(stm["fish_dr_num"][0])) / max(abs(float(stm["fish_dr_num"][0])), 1e-30)
    ed = abs(av[0, 2] - float(stm["fish_dr_den"][0]))
    l_nc, _, _ = mono(cfg_c, x)
    print(f"(1) межа, {tag}: loss {loss:.6f} моноліт {l0:.6f} (без межі {l_nc:.6f}); град. фішок {e1:.2e}, роутера {e2:.2e}; "
          f"Σrms·wn {en:.1e}, Σwn {av[0, 2]:.0f}/{float(stm['fish_dr_den'][0]):.0f}")
    assert abs(loss - l0) < 2e-5 * abs(l0) and e1 < 2e-4 and e2 < 2e-4 and en < 1e-5 and ed == 0
    assert abs(l_nc - l0) > 1e-6, "межа нічого не змінила — тест не перевіряє межу"
    if tag == "рядок від EOS":
        assert av[0, 2] == 0, "ref=mid: рядок від EOS не має бути в середньому межі"

# ---------------------------------------------------------------- (2) mix_ctx
cfg_m = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=dict(base_extra, mix_ctx=True))
u = np.random.default_rng(7).standard_normal(d).astype(np.float32) * 0.3
l0, g0, _ = mono(cfg_m, x_mid, {"mix_u": jnp.asarray(u)})
_, loss, fb, stats = mesh_fb(cfg_m, [x_mid] * W, mix_u=u)
eu = rel(fb["grads"]["mix_u"], g0["mix_u"])
e1 = max(rel(fb["grads"]["layers"][0][k], g0["fish"][k]) for k in ms.FKEYS)
l_off, _, _ = mono(cfg0, x_mid)
_, loss_u0, _, _ = mesh_fb(cfg_m, [x_mid] * W, mix_u=np.zeros(d, np.float32))
_, loss_off, _, _ = mesh_fb(cfg0, [x_mid] * W)
print(f"(2) mix_ctx: loss {loss:.6f} моноліт {l0:.6f} (без mix_ctx {l_off:.6f}); град. mix_u {eu:.2e} (|g| "
      f"{float(np.linalg.norm(np.asarray(g0['mix_u']))):.3e}), фішок {e1:.2e}; u=0: {loss_u0:.7f} == без прапорця {loss_off:.7f}")
assert abs(loss - l0) < 2e-5 * abs(l0) and eu < 2e-4 and e1 < 2e-4 and float(np.linalg.norm(np.asarray(g0["mix_u"]))) > 0
assert abs(loss_u0 - loss_off) < 1e-6 * abs(loss_off)

# ---------------------------------------------------------------- (3) повний крок
cfg_f = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=dict(base_extra, mix_ctx=True, **R3))
icfg = dataclasses.replace(main5.icfg("f32"), lr_peak=3e-3, lr_mul=(("fish.", 0.25), ("final.", 0.25)),
                           gear_cap=(("fish.up", 0.25), ("fish.norm", 0.25)))
step = ms2.make_train_step2(cfg_f, consts, mesh, icfg, rollback=False)
mu0 = ms.put(u.astype(np.float32), mesh, R)
state = {"rest": ms.put(rest, mesh, R), "layers": layers, "routers": routers, "tau": tau_m, "step": 0,
         "opt": step.init_opt(layers, routers, mu0), "capr": step.block.zeros_capr(), "mix_u": mu0}
xs = [mk(10 + c, c % 2 == 0) for c in range(W)]
xyW = np.concatenate(xs).astype(np.int32)
batch = {"xy": ms.put(xyW, mesh, S), "prep": ms.put(prep_np(xyW), mesh, S), "lr": np.float32(3e-3), "card": 1}
caps, ls = [], []
for it in range(4):
    c_before = float(np.asarray(state["capr"][0])[0])
    state, m = step(state, batch)
    lg = step.logs(m)
    av = np.asarray(m["fb"]["avs"][0]).reshape(-1, 3)
    dr = av[:, 1].sum() / av[:, 2].sum()
    want = dr if c_before <= 0 else 0.98 * c_before + 0.02 * dr
    got = float(np.asarray(state["capr"][0])[0])
    caps.append(got)
    ls.append((m["loss"], lg["loss_host"]))
    assert abs(got - want) < 1e-5 * abs(want), (got, want)
    assert abs(m["loss"] - lg["loss_host"]) < 1e-5 * abs(lg["loss_host"]), (m["loss"], lg["loss_host"])
du = float(np.linalg.norm(np.asarray(state["mix_u"], np.float64) - u))
print(f"(3) крок: межа capr {['%.4f' % c for c in caps]} (EMA β=0.98 від середнього rms рядків не від EOS); "
      f"loss пристрій/хост {[(round(a, 5), round(b, 5)) for a, b in ls]}; |Δmix_u| {du:.3e}; stats {sorted(k for k in lg['stats'] if 'mix' in k or 'dr' in k)}")
assert du > 0 and caps[0] > 0

# ---------------------------------------------------------------- (4) B=2: цикл по рядках == без циклу (t1f)
ext2 = dict(base_extra, **bench2.VARIANTS["t1f"], mix_ctx=True, **R3)
cfg_a = bt.make_cfg("small", 2, 0, 1, E, dtype="f32", extra=dict(ext2, row_loop=False))
cfg_b = bt.make_cfg("small", 2, 0, 1, E, dtype="f32", extra=dict(ext2, row_loop=True))
cfg_c2 = bt.make_cfg("small", 2, 0, 1, E, dtype="f32", extra=dict(ext2, row_loop=True, fish_remat=False, fish_fast_cumsum=True))
xs8 = [mk(30 + c, c % 3 == 0) for c in range(2 * W)]
outs = {}
for nm, cf in (("без циклу", cfg_a), ("цикл", cfg_b), ("цикл+no_remat+fast_cumsum", cfg_c2)):
    st2, loss, fb, stats = mesh_fb(cf, xs8, capr=caps[-1], mix_u=u)
    for split in (False, True):
        fb2 = st2.forward_backward(ms.put(rest, mesh, R), layers, routers, ms.put(np.concatenate(xs8).astype(np.int32), mesh, S),
                                   ms.put(prep_np(np.concatenate(xs8)), mesh, S), tau_m, split=split,
                                   capr=[ms.put(np.asarray([caps[-1]], np.float32), mesh, R)],
                                   mix_u=ms.put(u, mesh, R))
        outs[(nm, split)] = fb2
    xyE = ms.put(np.concatenate(xs8).astype(np.int32), mesh, S)
    prE = ms.put(dict(prep_np(np.concatenate(xs8)), first128=np.ones((2 * W, T), np.int8)), mesh, S)
    ew, h0 = st2.eval_loss(ms.put(rest, mesh, R), layers, routers, xyE, prE, tau_m, fish=True,
                           capr=[ms.put(np.asarray([caps[-1]], np.float32), mesh, R)], mix_u=ms.put(u, mesh, R))
    eo, _ = st2.eval_loss(ms.put(rest, mesh, R), layers, routers, xyE, prE, tau_m, fish=False, h0=h0,
                          capr=[ms.put(np.asarray([caps[-1]], np.float32), mesh, R)], mix_u=ms.put(u, mesh, R))
    outs[(nm, "eval")] = (np.asarray(ew), np.asarray(eo))
ref = outs[("без циклу", False)]
for key, fb2 in outs.items():
    if key[1] == "eval":
        continue
    lsum = lambda f: float(np.asarray(f["rvec"])[:, 0].mean())
    e1 = max(rel(fb2["grads"]["layers"][0][k], ref["grads"]["layers"][0][k]) for k in ms.FKEYS)
    e2 = rel(fb2["grads"]["routers"][0], ref["grads"]["routers"][0])
    e3 = rel(fb2["grads"]["mix_u"], ref["grads"]["mix_u"])
    e4 = rel(fb2["tau_new"], ref["tau_new"])
    el = abs(lsum(fb2) - lsum(ref)) / abs(lsum(ref))
    print(f"(4) B=2 {key[0]:28s} split={key[1]!s:5s}: Δloss {el:.1e}, град. фішок {e1:.1e}, роутера {e2:.1e}, mix_u {e3:.1e}, tau {e4:.1e}")
    assert el < 1e-6 and e1 < 1e-4 and e2 < 1e-4 and e3 < 1e-4 and e4 < 1e-6
evr = outs[("без циклу", "eval")]
for nm in ("цикл", "цикл+no_remat+fast_cumsum"):
    ev = outs[(nm, "eval")]
    print(f"    eval {nm}: з фішками {ev[0][0]:.6f} / без {ev[1][0]:.6f} (без циклу {evr[0][0]:.6f} / {evr[1][0]:.6f})")
    assert rel(ev[0], evr[0]) < 1e-6 and rel(ev[1], evr[1]) < 1e-6

# ---------------------------------------------------------------- (5) B=2 з хвостом агента хвоста (t1f_tail: block3, qkv_pack,
# ce_gather) — цикл по рядках == без циклу (власний VJP уваги всередині циклу)
ext3 = dict(base_extra, **bench2.VARIANTS["t1f_tail"], mix_ctx=True, **R3)
pair = {}
for nm, rl in (("без циклу", False), ("цикл", True)):
    cf = bt.make_cfg("small", 2, 0, 1, E, dtype="f32", extra=dict(ext3, row_loop=rl))
    _, _, fb5, _ = mesh_fb(cf, xs8, capr=caps[-1], mix_u=u)
    pair[nm] = fb5
a5, b5 = pair["без циклу"], pair["цикл"]
e1 = max(rel(b5["grads"]["layers"][0][k], a5["grads"]["layers"][0][k]) for k in ms.FKEYS)
e3 = rel(b5["grads"]["mix_u"], a5["grads"]["mix_u"])
el = rel(np.asarray(b5["rvec"])[:, 0], np.asarray(a5["rvec"])[:, 0])
print(f"(5) B=2 t1f_tail (block3): Δloss {el:.1e}, град. фішок {e1:.1e}, mix_u {e3:.1e}")
assert el < 1e-6 and e1 < 1e-4 and e3 < 1e-4
print("OK")
