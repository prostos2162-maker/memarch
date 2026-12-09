"""block_attn (сесія 10, власний VJP) проти block_ref: pv="f32" — уперед побітово, градієнти до округлення;
pv="ref" (точність ядер TPU) — до рівня bf16. Трос v4: pv="ref" проти "f32" — до рівня bf16.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_attn_block2.py"""
import os, sys, dataclasses
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import attn

rel = lambda a, b: float(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)).max() / (jnp.abs(b.astype(jnp.float32)).max() + 1e-12))
for dt in (jnp.float32, jnp.bfloat16):
    for (T, w) in ((256, 64), (512, 128), (128, 64)):
        ks = jax.random.split(jax.random.PRNGKey(T + w), 4)
        q, k, v = (jax.random.normal(kk, (2, 3, T, 16)).astype(dt) for kk in ks[:3])
        ct = jax.random.normal(ks[3], (2, 3, T, 16)).astype(dt)
        a = attn.block_ref(q, k, v, w, 2)
        b = attn.local_attention(q, k, v, w, "block2", "f32")
        c = attn.local_attention(q, k, v, w, "block2", "ref")
        f = lambda fn: jax.grad(lambda q, k, v: (fn(q, k, v).astype(jnp.float32) * ct.astype(jnp.float32)).sum(), (0, 1, 2))(q, k, v)
        ga = f(lambda *x: attn.block_ref(*x, w, 2))
        gb = f(lambda *x: attn.local_attention(*x, w, "block2", "f32"))
        gc = f(lambda *x: attn.local_attention(*x, w, "block2", "ref"))
        same = bool(jnp.array_equal(a, b))
        eb = max(rel(x, y) for x, y in zip(gb, ga))
        ec = max(rel(x, y) for x, y in zip(gc, ga))
        print(f"{dt.__name__} T={T} w={w}: f32 уперед побітово {same}, град {eb:.1e}; ref уперед {rel(c, a):.1e}, град {ec:.1e}")
        assert same and eb < (1e-5 if dt == jnp.float32 else 2e-2) and rel(c, a) < 3e-2 and ec < 6e-2
# --- трос v4, pv="ref" проти "f32" (повний стовбур малої моделі до rope1)
from trn import bench_trn as bt
from memarch_jax import model
cfg = bt.make_cfg("small", 1, 0, 1, 8, extra=dict(rope_read="v4"))
consts, lt = bt.make_consts(cfg)
params = model.init_params(jax.random.PRNGKey(0), cfg, lt)
g = np.random.default_rng(0)
xy = np.minimum(g.zipf(1.3, (1, cfg.T + 1)) + 4, cfg.V - 2).astype(np.int32); xy[0, 0] = bt.EOS
from memarch_jax import induct
c_, on, bk, src = induct.induct_raw(xy[:, :-1], cfg.V, consts["lock_bucket"])
prep = dict(cand=jnp.asarray(c_, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32))
tau = model.init_tau(cfg)
run = lambda cf: model.forward_trunk(params, consts, jnp.asarray(xy[:, :-1]), prep, tau, cf, True, False, None)
r0 = run(cfg)
r1 = run(dataclasses.replace(cfg, rope_pv="ref"))
print(f"трос v4 bf16: pv=ref проти f32 — h {rel(r1['h'], r0['h']):.1e}, rope_share {float(r1['stats']['rope_share']):.4f}/{float(r0['stats']['rope_share']):.4f}")
assert rel(r1["h"], r0["h"]) < 3e-2
print("OK")
