"""Трос v4 (rope_v4.py) == rope.rope_attention(route="exact", зібране читання): втрата і градієнти всієї моделі.
Низький поріг (багато якорів, трос справді читає), кілька документів у рядку (маска документів), T більше блока
запитів (цикл по блоках). f32. Запуск: PYTHONIOENCODING=utf-8 python tests/test_rope_v4.py"""
import os, sys, dataclasses
os.environ.setdefault("ROPE_V4_QB", "256")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_default_matmul_precision", "highest")
from memarch_jax import model, induct
from trn import bench_trn as bt

for T, gather in ((256, "rows"), (1024, "rows"), (1024, "elem")):
    from memarch_jax import rope_v4
    rope_v4.GATHER = gather
    cfg = bt.make_cfg("small", 2, T, 1, 4, dtype="f32")
    consts, lt = bt.make_consts(cfg)
    p = model.init_params(jax.random.PRNGKey(0), cfg, lt)
    g = np.random.default_rng(1); V = cfg.V
    xy = np.minimum(g.zipf(1.2, (2, T + 1)) + 4, V - 2).astype(np.int64)
    xy[:, 0] = 3; xy[0, T // 2] = 3; xy[1, T // 3] = 3; xy[1, 2 * T // 3] = 3
    c, on, bk, src = induct.induct_raw(xy[:, :-1], V, consts["lock_bucket"])
    prep = dict(cand=jnp.asarray(c, jnp.int32), on=jnp.asarray(on), bk=jnp.asarray(bk, jnp.int32), src=jnp.asarray(src, jnp.int32))
    for tau_r in (2.0, 6.0):
        tau = jnp.asarray([7.5, tau_r], jnp.float32)
        outs = {}
        for rd in ("v3", "v4", "v4p"):
            c2 = dataclasses.replace(cfg, rope_read=rd[:2], rope_v4_prefix=rd == "v4p")
            f = lambda pp: model.train_loss(pp, consts, jnp.asarray(xy, jnp.int32), prep, tau, c2)
            (l, (tn, terms, st)), gr = jax.jit(jax.value_and_grad(f, has_aux=True))(p)
            outs[rd] = (float(l), gr, float(st["rope_share"]), float(st["rope_anchors"]))
        assert abs(outs["v4p"][0] - outs["v4"][0]) < 2e-6 * abs(outs["v4"][0]), "префікс ключів змінив втрату"
        gp = max(float(jnp.abs(x - y).max() / (jnp.abs(x).max() + 1e-12)) for x, y in
                 zip(jax.tree_util.tree_leaves(outs["v4"][1]), jax.tree_util.tree_leaves(outs["v4p"][1])) if float(jnp.abs(x).max()) > 0)
        assert gp < 3e-3, gp
        a, b = outs["v3"], outs["v4"]
        # dW голів (head, l_head1) у власному зворотному проході CE округлюється до bf16 → крихітна різниця входу
        # перемикає округлення окремих елементів (до ~1e-3); решта тензорів має збігатись до ~1e-4
        fa = jax.tree_util.tree_flatten_with_path(a[1])[0]
        rd_ = lambda x, y: float(jnp.abs(x - y).max() / (jnp.abs(x).max() + 1e-12))
        heads = max(rd_(x, y) for (pth, x), y in zip(fa, jax.tree_util.tree_leaves(b[1])) if str(pth[0].key) in ("head", "l_head1"))
        eg = max(rd_(x, y) for (pth, x), y in zip(fa, jax.tree_util.tree_leaves(b[1]))
                 if float(jnp.abs(x).max()) > 0 and str(pth[0].key) not in ("head", "l_head1"))
        assert heads < 3e-3, heads
        print(f"T={T} {gather} поріг {tau_r}: loss v3 {a[0]:.7f} / v4 {b[0]:.7f}; відн. різниця градієнтів {eg:.2e}; "
              f"частка троса {a[2]:.4f}/{b[2]:.4f}; якорів {a[3]:.3f}")
        assert abs(a[0] - b[0]) < 2e-6 * abs(a[0]) and eg < 2e-4 and abs(a[2] - b[2]) < 1e-5 and a[2] > 0.01
print("OK")
