"""25.11: балансування фішок (--fish_bal_lr), облік експозиції (trn/fish_load.FishLoadLog), EMA (trn/fish_load.FishEMA).
 (A) route2 з bias=0 == без bias (побітово), з bias — інші вибори, ті самі gate-ваги з незміщених pr;
 (B) сам механізм: роутер з перекосом (2 фішки беруть ~всі слова) → після кроків bal_update частки вирівнюються;
 (C) крок meshstep2 (4 CPU-ядра, 8 фішок): прапорець вимкнено → без fbias і av (W,3) (як було); увімкнено → перший
     крок той самий loss/ваги, що без прапорця (bias=0), далі bias ≠ 0, синтетика міняє лише свій рядок, лог з av_rows
     == loads кроку; без прапорця жодних нових ключів стану;
 (D) FishEMA: f32 — точна формула; bf16 — стохастичне округлення без зсуву; програма eval тих самих форм;
 (E) FishLoadLog: голодні, прив'язка до виду, точність оцінки за вибіркою, state_dict.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_fish_bal.py"""
import os, sys, dataclasses
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import PartitionSpec as P
jax.config.update("jax_default_matmul_precision", "highest")
from memarch_jax import model
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, fishsplit as fsp, fish_load as fload

F32 = jnp.float32

# ---------------------------------------------------------------- (A)
E, d, N = 16, 64, 1024
rng = np.random.default_rng(0)
cfgA = bt.make_cfg("small", 1, 0, 1, E, dtype="f32", extra=dict(rope_read="v4", **main5.cfg_extra(remind=False)))
cfgA = dataclasses.replace(cfgA, fish_cap=1.0, fish_topk=2)
h = jnp.asarray(rng.standard_normal((1, N, d)), F32)
x = jnp.asarray(rng.integers(5, 100, (1, N)), jnp.int32)
w = jnp.asarray(rng.standard_normal((d, E)) * 0.3, F32)
cfgA = dataclasses.replace(cfgA, d=d)
o0, r0 = fsp.route2_with_res(w, h, x, cfgA, None)
o1, r1 = fsp.route2_with_res(w, h, x, cfgA, None, jnp.zeros((E,), F32))
same = all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(jax.tree_util.tree_leaves((o0, r0)), jax.tree_util.tree_leaves((o1, r1))))
bias = jnp.asarray(rng.standard_normal(E) * 2, F32)
o2, r2 = fsp.route2_with_res(w, h, x, cfgA, None, bias)
gi0, gi2 = np.asarray(r0[3]), np.asarray(r2[3])
pr2, gv2 = np.asarray(r2[1]), np.asarray(r2[4])
gv_ref = np.take_along_axis(pr2, gi2, 1); gv_ref = gv_ref / gv_ref.sum(1, keepdims=True)
print(f"(A) bias=0 побітово як без bias: {same}; з bias інших виборів {np.mean(gi0 != gi2):.2%}; gate з pr: "
      f"{np.abs(gv2 - gv_ref).max():.1e}")
assert same and np.mean(gi0 != gi2) > 0.05 and np.abs(gv2 - gv_ref).max() < 1e-6

# ---------------------------------------------------------------- (B)
wb = np.asarray(rng.standard_normal((d, E)) * 0.3, np.float32)
hb = rng.standard_normal((1, N, d)).astype(np.float32)
hb += 2.0 * (wb[:, 0] + wb[:, 1])[None, None, :] / np.linalg.norm(wb[:, 0] + wb[:, 1])   # перекіс у бік фішок 0, 1
hb, wb = jnp.asarray(hb), jnp.asarray(wb)
route_load = jax.jit(lambda b: fsp.route2(wb, hb, x, cfgA, None, b)[5])
b = jnp.zeros((E,), F32)
l_start = np.asarray(route_load(b)) * E
hist = []
for it in range(400):
    ld = route_load(b)
    b = fsp.bal_update(b, ld, 0.02)
    hist.append(float(np.max(np.asarray(ld)) * E))
l_end = np.asarray(route_load(b)) * E
print(f"(B) перекіс: частка × E до max {l_start.max():.2f} min {l_start.min():.3f}; після 400 кроків bal max {l_end.max():.2f} "
      f"min {l_end.min():.3f}; |bias| ≤ {float(jnp.max(jnp.abs(b))):.2f}, mean(bias) {float(jnp.mean(b)):.1e}")
assert l_start.max() > 3 and l_end.max() < 1.35 and l_end.min() > 0.7 and abs(float(jnp.mean(b))) < 1e-5

# ---------------------------------------------------------------- (C)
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
icfg = dataclasses.replace(main5.icfg("f32"), lr_peak=3e-3)
icfg = dataclasses.replace(icfg, card_by_kind=True, cards=3)
cfg_on = dataclasses.replace(cfg, fish_bal_lr=0.05)
s_off = ms2.make_train_step2(cfg, consts, mesh, icfg)
s_on = ms2.make_train_step2(cfg_on, consts, mesh, icfg)
mk_state = lambda s: {"rest": rest_m, "layers": layers, "routers": routers, "tau": tau_m, "step": 0,
                      "opt": s.init_opt(layers, routers)}
A, B = mk_state(s_off), mk_state(s_on)
xs = [mk(10 + c) for c in range(W)]
xyW = np.concatenate(xs).astype(np.int32)
batch = {"xy": ms.put(xyW, mesh, S), "prep": ms.put(prep_np(xyW), mesh, S), "lr": np.float32(3e-3), "card": 1}
A, ma = s_off(A, batch)
B, mb = s_on(B, batch)
e = max(rel(B["layers"][0][k], A["layers"][0][k]) for k in ms.FKEYS)
print(f"(C) крок 0: loss без {ma['loss']:.6f} з bal {mb['loss']:.6f}; ваги фішок {e:.1e}, роутер {rel(B['routers'][0], A['routers'][0]):.1e}; "
      f"ключі стану без прапорця: {sorted(set(A) - {'rest', 'layers', 'routers', 'tau', 'step', 'opt'})}")
assert ma["loss"] == mb["loss"] and e == 0.0 and "fbias" not in A and "av_rows" not in ma
assert np.asarray(ma["fb"]["avs"][0]).shape == (W, 3) and np.asarray(mb["fb"]["avs"][0]).shape == (W, 3 + E)
lg_on, lg_off = s_on.logs(mb), s_off.logs(ma)
assert abs(lg_on["loss_host"] - lg_off["loss_host"]) < 1e-9 and lg_on["stats"]["fish_load_max"] == lg_off["stats"]["fish_load_max"]
# лог з av_rows == loads того самого кроку
la = fload.loads_from_av(mb["av_rows"], 1, E, s_on.block.av_w)[0]
assert np.abs(la - np.asarray(mb["fb"]["loads"][0], np.float64)).max() < 1e-7
b1 = np.asarray(B["fbias"][0][0])
ld = np.asarray(mb["fb"]["loads"][0], np.float64).mean(0)
exp_b = 0.05 * np.sign(ld.sum() / E - ld); exp_b -= exp_b.mean()
print(f"    bias після кроку 0: {np.round(b1, 3).tolist()} (очікувано {np.round(exp_b, 3).tolist()})")
assert np.abs(b1 - exp_b).max() < 1e-6 and np.all(np.asarray(B["fbias"][0][1]) == 0)
# синтетика — лише рядок 1
bs = dict(batch, card=2, _syn=True)
B2, _ = s_on(B, bs)
assert np.array_equal(np.asarray(B2["fbias"][0][0]), b1) and np.any(np.asarray(B2["fbias"][0][1]) != 0)
ls_on, ls_off = [], []
for i in range(6):
    A, ma = s_off(A, batch); B, mb = s_on(B, batch)
    ls_off.append(ma["loss"]); ls_on.append(mb["loss"])
lm = lambda m_, s_: s_.logs(m_)["stats"]
print(f"    6 кроків: loss без {ls_off[0]:.4f}→{ls_off[-1]:.4f}, з bal {ls_on[0]:.4f}→{ls_on[-1]:.4f}; "
      f"fish_load_max без {lm(ma, s_off)['fish_load_max']:.3f} з {lm(mb, s_on)['fish_load_max']:.3f}; "
      f"drop_est без {lm(ma, s_off)['fish_drop_est']:.4f} з {lm(mb, s_on)['fish_drop_est']:.4f}")
assert np.isfinite(ls_on).all() and ls_on[-1] < ls_on[0]
# eval: той самий шлях з парою (capr, bias) і без (bias 0 → обгортка)
ev_c = s_on.block.capr_pair(B)[0]
xyE, prE = batch["xy"], batch["prep"]
r_on, _ = s_on.block.eval_loss(rest_m, B["layers"], B["routers"], xyE, prE, tau_m, capr=ev_c)
r_z, _ = s_on.block.eval_loss(rest_m, B["layers"], B["routers"], xyE, prE, tau_m)
print(f"    eval з bias тексту {float(np.asarray(r_on)[0]):.5f}, bias 0 {float(np.asarray(r_z)[0]):.5f}")
assert np.isfinite(np.asarray(r_on)).all()

# ---------------------------------------------------------------- (D)
for dt in ("f32", "bf16"):
    em = fload.FishEMA(mesh, 0.9, every=2, dtype=dt, chunks=3)
    em.init(layers, routers)
    ref = {k: np.asarray(layers[0][k], np.float64) for k in ms.FKEYS}
    ref_r = np.asarray(routers[0], np.float64)
    cur_l, cur_r = layers, routers
    for i in range(1, 9):
        # справжні кроки: різні зміни різних елементів (біти SR fmul беруться зі значень)
        cur_l = [{k: v + jnp.float32(0.01) * jax.random.normal(jax.random.PRNGKey(100 + i), v.shape, v.dtype)
                  for k, v in cur_l[0].items()}]
        cur_l = [ms.put(cur_l[0], mesh, S)]
        cur_r = [ms.put(cur_r[0] * jnp.float32(1.01), mesh, R)]
        if em.maybe_update(i, cur_l, cur_r):
            a = 0.9 ** 2
            ref = {k: a * ref[k] + (1 - a) * np.asarray(cur_l[0][k], np.float64) for k in ref}
            ref_r = a * ref_r + (1 - a) * np.asarray(cur_r[0], np.float64)
    err = {k: float(np.abs(np.asarray(em.layers[0][k], np.float64) - ref[k]).max() / (np.abs(ref[k]).max() + 1e-30)) for k in ref}
    bias_ = {k: float(np.mean(np.asarray(em.layers[0][k], np.float64) - ref[k]) / (np.mean(np.abs(ref[k])) + 1e-30)) for k in ref}
    er = rel(em.routers[0], ref_r)
    el, erw = em.eval_weights(layers, routers)
    print(f"(D) EMA {dt}: оновлень {em.n_upd}; відн. похибка {max(err.values()):.1e}, зсув {max(abs(v) for v in bias_.values()):.1e}, "
          f"роутер {er:.1e}; eval dtype {el[0]['up'].dtype}/{erw[0].dtype}")
    assert em.n_upd == 4 and er < 1e-6 and el[0]["up"].dtype == layers[0]["up"].dtype and erw[0].dtype == routers[0].dtype
    if dt == "f32":
        assert max(err.values()) < 1e-6
    else:
        # SR: кожне оновлення ≤ 1 ulp на елемент, згасає з a → межа ≈ ulp/(1−a) ≈ 5 ulp (2^-8 відн.); зсуву немає
        assert max(err.values()) < 6 * 2 ** -8 and max(abs(v) for v in bias_.values()) < 2e-4
    # знімок/відновлення (як чекпойнт)
    tr = jax.device_get(em.tree())
    em2 = fload.FishEMA(mesh, 0.9, every=2, dtype=dt)
    ok = em2.load(tr, em.meta(), lambda t_: ms.put(t_, mesh, S), lambda t_: ms.put(t_, mesh, R), layers, routers)
    assert ok and em2.n_upd == em.n_upd and all(np.array_equal(np.asarray(em2.layers[0][k]), np.asarray(em.layers[0][k])) for k in ms.FKEYS)

# ---------------------------------------------------------------- (E)
fl = fload.FishLoadLog(1, 8, 3, n_loc=1000, k=2, cap_slots=250, W=2, starve_thr=0.25)
gen = np.random.default_rng(1)
true = np.zeros(8)
for st in range(300):
    card = 0 if st % 3 else 1
    base = np.full(8, 1 / 8)
    base[7] = 0.01; base[:7] += (1 / 8 - 0.01) / 7                   # фішка 7 голодна
    if card == 1:
        base = base * np.array([3, 1, 1, 1, 1, 1, 1, 1]); base /= base.sum()   # фішка 0 — «фішка виду 1»
    l_ = np.stack([base, base])
    true += base * 2 * 1000 * 2
    fl.note_step(card)
    if st % 5 == 0 or card == 1:                  # вибірка, як кроки зі статистиками
        fl.add(card, [l_], exact=False)
rep = fl.report()
lay = rep["layers"][0]
est = np.asarray(lay["tok"], np.float64)
print(f"(E) голодні {lay['starved']}, share_min {lay['share_min']}, прив'язка max {lay['kind_bind_max']} top {lay['kind_bind_top'][:2]}, "
      f"оцінка накопиченого відн. {np.abs(est - true).max() / true.max():.1e}, exact {rep['exact']}")
assert lay["starved"] == [7] and lay["kind_bind_top"][0][0] == 0 and lay["kind_bind_top"][0][1] == 1 and not rep["exact"]
assert np.abs(est - true).max() / true.max() < 1e-6
fl2 = fload.FishLoadLog(1, 8, 3, n_loc=1000, k=2, cap_slots=250, W=2)
assert fl2.load_state_dict(fl.state_dict()) and fl2.report()["layers"][0]["tok"] == lay["tok"]

# ---------------------------------------------------------------- (F) --fish_refill: відмовлені місткістю слова — у вільні фішки
E, d, N = 32, 64, 2048
rng = np.random.default_rng(3)
cF = dataclasses.replace(cfgA, d=d, fish_cap=1.0, fish_topk=2, fish_center=True, fish_center_skip_eos=True)
cen = rng.standard_normal((3, d)) * 2.0
hF = jnp.asarray((cen[rng.integers(0, 3, N)] + rng.standard_normal((N, d)))[None], F32)    # скупчені слова ядра
xF = np.asarray(rng.integers(5, 100, (1, N)), np.int32); xF[0, ::97] = cF.rope_doc_eos
xF = jnp.asarray(xF)
wF = jnp.asarray(rng.standard_normal((d, E)) * 0.3, F32)
nF = jnp.asarray(1 + 0.1 * rng.standard_normal((E, d)), F32)
cap = fsp.cap_of(cF, N, E)
valid = np.asarray(xF[0] != cF.rope_doc_eos)
for R_ in (0, 2, 4):
    c_ = dataclasses.replace(cF, fish_refill=R_)
    (xe, gw, tok, slot, aux, load), res = fsp.route2_with_res(wF, hF, xF, c_, nF)
    gi_ = np.asarray(res[3]); sl = np.asarray(slot)
    kept = float(np.mean(sl[valid] >= 0))
    cnt = np.bincount(gi_[valid].reshape(-1), minlength=E)
    print(f"(F) refill {R_}: kept {kept:.4f}, різні фішки слова {bool(np.all(gi_[:, 0] != gi_[:, 1]))}, "
          f"max запитів на фішку {cnt.max()} (cap {cap})")
    assert np.all(gi_[:, 0] != gi_[:, 1])
    if R_ == 0:
        kept0 = kept
        o_ref = fsp.route2_with_res(wF, hF, xF, cF, nF)       # без поля → побітово те саме
        assert all(np.array_equal(np.asarray(a_), np.asarray(b_)) for a_, b_ in
                   zip(jax.tree_util.tree_leaves(o_ref), jax.tree_util.tree_leaves(((xe, gw, tok, slot, aux, load), res))))
    if R_ == 4:
        assert kept > 0.99 and kept > kept0 + 0.05, (kept, kept0)
        # аналітичний VJP роутера (route2_bwd, як у кроці) == автодиф того самого route2 з дозаповненням
        r1 = jnp.asarray(rng.standard_normal(xe.shape), F32); r2 = jnp.asarray(rng.standard_normal(gw.shape), F32)
        def f_(w_, h_, n_):
            o = fsp.route2(w_, h_, xF, c_, n_)
            return jnp.sum(o[0] * r1) + jnp.sum(o[1] * r2) + 0.7 * o[4]
        gw_a, gh_a, gn_a = jax.grad(f_, argnums=(0, 1, 2))(wF, hF, nF)
        dw, dh, dn = fsp.route2_bwd(wF, hF, nF, c_, (tok, slot) + res, r1, r2, jnp.float32(0.7))
        e3 = (rel(dw, gw_a), rel(dh, gh_a), rel(dn, gn_a))
        print(f"    VJP аналітичний vs автодиф: w {e3[0]:.1e}, h {e3[1]:.1e}, norm {e3[2]:.1e}")
        assert max(e3) < 1e-4

# ---------------------------------------------------------------- (G) 26.11: refill без −inf == стара версія (CPU), а
# стара при насиченні −inf → −FLT_MAX (як на trn2: побітовий no-op у trn_1126_1536) не робить нічого
import inspect
src_ = inspect.getsource(fsp.refill_assign_inf).replace("def refill_assign_inf", "def _ra_sat").replace(
    "jnp.float32(-jnp.inf)", "jnp.float32(-3.4028235e38)")
ns_ = dict(fsp.__dict__); exec(src_, ns_)
same_all = True
for seed in range(3):
    r2 = np.random.default_rng(seed)
    sc_ = jnp.asarray(r2.standard_normal((N, E)) * (0.3 + seed) + (r2.standard_normal(E) * 2)[None, :], F32)
    g_ = fsp._topk_idx(sc_, 2); vv = jnp.asarray(r2.random(N) > 0.05)
    for R_ in (1, 4):
        for cp_ in (cap, 64, 200):
            same_all &= np.array_equal(np.asarray(fsp.refill_assign(sc_, g_, cp_, R_, vv)),
                                       np.asarray(fsp.refill_assign_inf(sc_, g_, cp_, R_, vv)))
    sat_noop = (seed == 0 or sat_noop) and np.array_equal(np.asarray(ns_["_ra_sat"](sc_, g_, cap, 4, vv)), np.asarray(g_))
print(f"(G) refill без −inf == стара побітово: {same_all}; стара з насиченим −inf — no-op: {sat_noop}")
assert same_all and sat_noop
print("OK")
