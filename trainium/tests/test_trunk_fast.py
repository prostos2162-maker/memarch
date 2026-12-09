"""Сесія 12: швидкий стовбур (прапорці rope_read="v5", rope_anchor_notopk, rope_quantile_radix, trunk_attn="trunk_fast")
== старий (rope_read="v4", top_k, attn "block"/"block2").
 (1) замінники top_k (prims.topk_mask, first_positions, quantile_radix, anchors_from_surprise(notopk)) — ПОБІТОВО;
 (2) увага block_fast == block_ref (f32) і == block_attn (pv="ref");
 (3) вся модель (f32): втрата, градієнти всіх ваг, частка троса, якорі — v5+усі прапорці проти v4; кілька документів,
     T більше блока запитів, низький і високий поріг (трос справді читає);
 (4) стовбур bf16 (як на trn2): h, lh, c1, g, поріг, статистики;
 (5) блок стовбура meshstep2 на 4 CPU-ядрах: старий і новий — ті самі виходи (h, c1, g, rtn, упакований вектор);
     стовбур двома програмами (trunk_split) — побітово як однією.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_trunk_fast.py"""
import os, sys, dataclasses
os.environ.setdefault("ROPE_V4_QB", "256")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax import lax
from memarch_jax import model, induct, prims, rope, attn
from trn import bench_trn as bt, main5

FAST = dict(rope_read="v5", rope_anchor_notopk=True, rope_quantile_radix=True, trunk_attn="trunk_fast")
FAST_D = dict(FAST, trunk_attn="trunk_fast_nd", rope_v5_nodiv=True)          # варіант bench2 "t1d" (без ділення ймовірностей)
FAST_G = dict(FAST, rope_v5_groups=4)                                    # групи блоків запитів (t1g4; при T=1024, QB=256 — по 1 блоку)
rel = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max()
                         / (np.abs(np.asarray(b, np.float64)).max() + 1e-30))

# ---- (1) замінники top_k — побітово
r = np.random.default_rng(0)
bad = 0
for trial in range(24):
    B, T = 2, int(r.choice([64, 257, 1000, 8192]))
    A = int(r.integers(1, T))
    x = r.standard_normal((B, T)).astype(np.float32)
    if trial % 3 == 0:
        x = np.round(x * 4) / 4                        # багато рівних значень (порядок серед рівних — як у top_k)
    if trial % 4 == 1:
        x[:, r.random(T) < 0.5] = -np.inf
    x = jnp.asarray(x)
    _, ti = lax.top_k(x, A)
    bad += int((prims.topk_mask(x, A) != jnp.zeros((B, T), bool).at[jnp.arange(B)[:, None], ti].set(True)).sum())
    keep = jnp.asarray(r.random((B, T)) < r.random())
    key = (~keep).astype(jnp.int32) * T + jnp.arange(T, dtype=jnp.int32)[None]
    bad += int((prims.first_k_by_key(key, A) != prims.first_positions(keep, A)).sum())
    xs = jnp.asarray(r.standard_normal(int(r.integers(10, 100000))).astype(np.float32))
    for q in (0.9375, 0.5, 0.1):
        bad += int(np.asarray(prims.quantile(xs, q)) != np.asarray(prims.quantile_radix(xs, q)))
    s = jnp.asarray(r.standard_normal((B, T)).astype(np.float32) * 3).at[:, 0].set(1e4)
    for top in (True, False):
        o1 = rope.anchors_from_surprise(s, 0.5, A, top=top)
        o2 = rope.anchors_from_surprise(s, 0.5, A, top=top, notopk=True)
        bad += sum(int((u != w).sum()) for u, w in zip(o1, o2))
print(f"(1) top_k-замінники: розбіжностей {bad}")
assert bad == 0

# ---- (2) block_fast
for dt in (jnp.float32, jnp.bfloat16):
    g = np.random.default_rng(3)
    q, k, v = (jnp.asarray(g.standard_normal((1, 2, 512, 64)).astype(np.float32)).astype(dt) for _ in range(3))
    a0 = attn.block_ref(q, k, v, 128)
    a1 = attn.block_fast(q, k, v, 128)
    a2 = attn.block_attn(q, k, v, 128, 2, "ref")
    a3 = attn.block_fast(q, k, v, 128, 2, "ref")
    a4 = attn.block_fast(q, k, v, 128, nodiv=True)
    n1, n2 = int((a1 != a0).sum()), int((a3 != a2).sum())
    e4 = rel(a4.astype(jnp.float32), a0.astype(jnp.float32))
    print(f"(2) block_fast {jnp.dtype(dt).name}: відмінних елементів проти block_ref {n1}, проти block_attn(ref) {n2}; "
          f"nodiv проти block_ref {e4:.1e}")
    assert n1 == 0 and n2 == 0                      # ПОБІТОВО
    assert e4 < (2e-6 if dt == jnp.float32 else 1e-2)


# ---- (3) вся модель f32: v5 + усі прапорці проти v4
def batch(cfg, T, seed=1, B=2):
    g = np.random.default_rng(seed)
    V = cfg.V
    xy = np.minimum(g.zipf(1.2, (B, T + 1)) + 4, V - 2).astype(np.int64)
    xy[:, 0] = 3; xy[0, T // 2] = 3; xy[-1, T // 3] = 3; xy[-1, 2 * T // 3] = 3
    c, on, bk, src = induct.induct_raw(xy[:, :-1], V, bt.make_consts(cfg)[0]["lock_bucket"])
    prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32))
    return xy, prep


jax.config.update("jax_default_matmul_precision", "highest")
for T in (256, 1024):
    cfg = bt.make_cfg("small", 2, T, 1, 4, dtype="f32", extra=dict(rope_read="v4", attn_impl="block"))
    consts, lt = bt.make_consts(cfg)
    p = model.init_params(jax.random.PRNGKey(0), cfg, lt)
    xy, prep = batch(cfg, T)
    for tau_r in (2.0, 6.0):
        tau = jnp.asarray([7.5, tau_r], jnp.float32)
        outs = {}
        for name, c2 in (("v4", cfg), ("fast", dataclasses.replace(cfg, **FAST)), ("fast_d", dataclasses.replace(cfg, **FAST_D)),
                         ("fast_g", dataclasses.replace(cfg, **FAST_G))):
            f = lambda pp, c2=c2: model.train_loss(pp, consts, jnp.asarray(xy, jnp.int32), prep, tau, c2)
            (l, (tn, terms, st)), gr = jax.jit(jax.value_and_grad(f, has_aux=True))(p)
            outs[name] = (float(l), gr, float(st["rope_share"]), float(st["rope_anchors"]), np.asarray(tn))
        for fname in ("fast", "fast_d", "fast_g"):
            a, b = outs["v4"], outs[fname]
            fa = jax.tree_util.tree_flatten_with_path(a[1])[0]
            rd_ = lambda x, y: float(jnp.abs(x - y).max() / (jnp.abs(x).max() + 1e-12))
            heads = max(rd_(x, y) for (pth, x), y in zip(fa, jax.tree_util.tree_leaves(b[1])) if str(pth[0].key) in ("head", "l_head1"))
            eg = max(rd_(x, y) for (pth, x), y in zip(fa, jax.tree_util.tree_leaves(b[1]))
                     if float(jnp.abs(x).max()) > 0 and str(pth[0].key) not in ("head", "l_head1"))
            print(f"(3) T={T} поріг {tau_r}: loss v4 {a[0]:.7f} / {fname} {b[0]:.7f}; градієнти {eg:.1e} (голови {heads:.1e}); "
                  f"частка троса {a[2]:.5f}/{b[2]:.5f}; якорів {a[3]:.3f}/{b[3]:.3f}; tau {rel(b[4], a[4]):.0e}")
            assert abs(a[0] - b[0]) < 2e-6 * abs(a[0]) and eg < 2e-4 and heads < 3e-3
            assert abs(a[2] - b[2]) < 1e-5 and a[2] > 0.01 and a[3] == b[3] and rel(b[4], a[4]) == 0.0

# ---- (4) стовбур bf16
jax.config.update("jax_default_matmul_precision", "default")
T = 1024
cfg = bt.make_cfg("small", 2, T, 1, 4, dtype="bf16", extra=dict(rope_read="v4", attn_impl="block", **main5.cfg_extra()))
consts, lt = bt.make_consts(cfg)
p = model.init_params(jax.random.PRNGKey(1), cfg, lt)
xy, prep = batch(cfg, T, seed=5)
tau = jnp.asarray([7.5, 2.5], jnp.float32)
res = {}
FAST0 = dict(rope_anchor_notopk=True, rope_quantile_radix=True, trunk_attn="trunk_fast")   # варіант bench2 "t0" — лише побітові заміни
for name, c2 in (("v4", cfg), ("fast", dataclasses.replace(cfg, **FAST)), ("v3", dataclasses.replace(cfg, rope_read="v3")),
                 ("t0", dataclasses.replace(cfg, **FAST0))):
    ts = jax.jit(lambda pp, c2=c2: model.forward_trunk(pp, consts, jnp.asarray(xy[:, :-1], jnp.int32), prep, tau, c2))(p)
    res[name] = ts
a, b = res["v4"], res["fast"]


def hdiff(u, w):          # (max відносна різниця по слову, частка відмінних bf16-елементів)
    u, w = np.asarray(u["h"], np.float32), np.asarray(w["h"], np.float32)
    return float((np.abs(w - u).max(-1) / (np.abs(u).max(-1) + 1e-9)).max()), float(np.mean(u != w))
eh, ebits = hdiff(a, b)
eh3, ebits3 = hdiff(a, res["v3"])     # v3 ↔ v4 — пара, прийнята раніше як «та сама математика» (сесія 8)
print(f"(4) стовбур bf16: h fast↔v4: max відн. по слову {eh:.1e}, відмінних bf16 {ebits:.4f} "
      f"(прийнята пара v3↔v4: {eh3:.1e}, {ebits3:.4f}); c1/g однакові "
      f"{bool((a['c1'] == b['c1']).all() and (a['g'] == b['g']).all())}; поріг {float(a['rope_tau_new']):.6f}/{float(b['rope_tau_new']):.6f}; "
      f"частка троса {float(a['stats']['rope_share']):.5f}/{float(b['stats']['rope_share']):.5f}")
assert eh <= max(1.5 * eh3, 1e-2) and ebits <= max(1.5 * ebits3, 1e-2)
n0 = sum(int((np.asarray(res["t0"][k]) != np.asarray(a[k])).sum()) for k in ("h", "c1", "g", "rope_tau_new"))
print(f"(4) t0 (лише побітові заміни) проти v4: відмінних елементів {n0}")
assert n0 == 0
assert bool((a["c1"] == b["c1"]).all()) and bool((a["g"] == b["g"]).all())
assert float(a["rope_tau_new"]) == float(b["rope_tau_new"])
assert abs(float(a["stats"]["rope_share"]) - float(b["stats"]["rope_share"])) < 2e-3
assert float(a["stats"]["rope_anchors"]) == float(b["stats"]["rope_anchors"])

# ---- (5) блок стовбура meshstep2 на 4 ядрах
from jax.sharding import PartitionSpec as P
from trn import meshstep as ms, meshstep2 as ms2
W = 4
mesh = ms.make_mesh(jax.devices()[:W])
cfgm = bt.make_cfg("small", 1, 0, 1, 8, dtype="bf16", extra=dict(rope_read="v4", attn_impl="block", **main5.cfg_extra()))
cm, ltm = bt.make_consts(cfgm)
pm = model.init_params(jax.random.PRNGKey(2), cfgm, ltm)
rest = ms.put({k: v for k, v in pm.items() if k not in ("fish", "fish_moe_router")}, mesh, P())
Tm = cfgm.T
xys = np.concatenate([batch(cfgm, Tm, seed=20 + c, B=1)[0] for c in range(W)]).astype(np.int32)
pr = {k: np.concatenate([np.asarray(batch(cfgm, Tm, seed=20 + c, B=1)[1][k]) for c in range(W)]) for k in ("cand", "on", "bk", "src")}
g = np.random.default_rng(9)
pr["rem"] = (g.random((W, Tm)) < 0.05).astype(np.int8)
pr["rem_y"] = g.integers(1000, 1100, (W, Tm)).astype(np.int32)
xym, prm = ms.put(xys, mesh, P("x")), ms.put(pr, mesh, P("x"))
taum = ms.put(np.asarray([7.5, 2.5], np.float32), mesh, P())
outs = {}
HAVE_SPLIT = "trunk_split" in {f.name for f in dataclasses.fields(cfgm)}     # мій прапорець (у латці для оригіналу його немає)
for name, c2 in (("v4", cfgm), ("fast", dataclasses.replace(cfgm, **FAST))) +         ((("split", dataclasses.replace(cfgm, trunk_split=True, **FAST)),) if HAVE_SPLIT else ()):
    st = ms2.MeshStep2(c2, cm, mesh)
    outs[name] = [np.asarray(o) for o in st.trunk(rest, xym, prm, taum)]
    keys = st.keys["trunk"]
(h0, c10, g0, r0, v0), (h1, c11, g1, r1, v1) = outs["v4"], outs["fast"]
# у двох програмах доданок легкої голови рахується від h, уже округленого до bf16 (вихід програми); в одній програмі
# компілятор має право взяти неокруглене h («надлишкова точність» XLA CPU) — тому light відрізняється на ~2e-5 відн.
# (bf16-округлення входу CE); це доданок-стала замороженого стовбура (градієнтів фішок не змінює)
if HAVE_SPLIT:
    fo, so_ = outs["fast"], outs["split"]
    nsplit = sum(int((np.asarray(a_) != np.asarray(b_)).sum()) for a_, b_ in zip(fo[:4], so_[:4])) +         int((fo[4][:, 1:] != so_[4][:, 1:]).sum())
    elight = rel(so_[4][:, 0], fo[4][:, 0])
    print(f"(5) стовбур двома програмами (trunk_split) проти однієї: відмінних елементів (крім light) {nsplit}; light {elight:.1e}")
    assert nsplit == 0 and elight < 1e-4
ev = {k: (float(v0[:, 1 + i].mean()), float(v1[:, 1 + i].mean())) for i, k in enumerate(keys)}
print(f"(5) meshstep2.trunk 4 ядра: h {rel(h1.astype(np.float32), h0.astype(np.float32)):.1e}; rtn {r0}/{r1}; "
      f"light {v0[:, 0].mean():.6f}/{v1[:, 0].mean():.6f}; sit {rel(v1[:, 1 + len(keys):], v0[:, 1 + len(keys):]):.0e}; стат {ev}")
assert (c10 == c11).all() and (g0 == g1).all() and float(r0) == float(r1)
assert rel(h1.astype(np.float32), h0.astype(np.float32)) < 2e-2
assert abs(v0[:, 0].mean() - v1[:, 0].mean()) < 1e-3 * abs(v0[:, 0].mean())
assert rel(v1[:, 1 + len(keys):], v0[:, 1 + len(keys):]) == 0.0
for k, (x0, x1) in ev.items():
    assert abs(x0 - x1) < (2e-3 if k == "rope_share" else 1e-6), (k, x0, x1)

# (5b) розщеплений стовбур координатора (MeshStep2.trunk_h + side, сесія 12 в оригіналі), якщо він є: новий стовбур
# через нього == старий повний стовбур
stf = ms2.MeshStep2(dataclasses.replace(cfgm, **FAST), cm, mesh)
if hasattr(stf, "trunk_h") and hasattr(stf, "side"):
    stf.trunk(rest, xym, prm, taum)                       # порядок статистик (keys) — з повного стовбура
    hh, rr = (np.asarray(o) for o in stf.trunk_h(rest, xym, prm, taum))
    cc, gg, vv = (np.asarray(o) for o in stf.side(rest, jnp.asarray(hh), xym, prm))
    print(f"(5b) trunk_h+side (новий) проти повного старого: h {rel(hh.astype(np.float32), h0.astype(np.float32)):.1e}; "
          f"rtn {float(rr)}/{float(r0)}; light {vv[:, 0].mean():.6f}/{v0[:, 0].mean():.6f}")
    assert (cc == c10).all() and (gg == g0).all() and float(rr) == float(r0)
    assert rel(hh.astype(np.float32), h0.astype(np.float32)) < 2e-2
    assert abs(vv[:, 0].mean() - v0[:, 0].mean()) < 1e-3 * abs(v0[:, 0].mean())
    assert rel(vv[:, 1 + len(keys):], v0[:, 1 + len(keys):]) == 0.0
print("OK")
