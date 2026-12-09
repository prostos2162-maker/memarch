"""route2/apply2/combine2 (сесія 10, без розсіювань, xe на ядрі слів) проти route_stacked/apply/combine_stacked:
вперед — побітово (f32 і bf16), назад (VJP за w, h, norm, up, down) — до округлення.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_fishsplit2.py"""
import os, sys, dataclasses
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from trn import bench_trn as bt, fishsplit as fsp

F32 = jnp.float32


def run(dtype, cap, seed=0):
    E = 8
    cfg = dataclasses.replace(bt.make_cfg("small", 1, 0, 1, E, dtype=dtype), fish_cap=cap)
    B, T, d, HF = 2, cfg.T, cfg.d, cfg.fish_hf
    g = np.random.default_rng(seed)
    cdt = cfg.cdt
    h = jnp.asarray(g.standard_normal((B, T, d)), cdt)
    x = np.minimum(g.zipf(1.3, (B, T)) + 4, cfg.V - 2).astype(np.int32)
    x[:, 0] = bt.EOS; x[0, 77] = bt.EOS; x[1, 5] = bt.EOS
    x = jnp.asarray(x)
    w = jnp.asarray(g.standard_normal((d, E)) * 0.5, cdt)
    norm = jnp.asarray(1 + 0.1 * g.standard_normal((E, d)), cdt)
    up = jnp.asarray(g.standard_normal((E, d, HF)) * d ** -0.5, cdt)
    down = jnp.asarray(g.standard_normal((E, HF, d)) * HF ** -0.5, cdt)

    def old(w, h, norm, up, down):
        xg, gw, tok, aux, load = fsp.route_stacked(w, h, x, cfg)
        ys = jnp.stack([fsp.apply(norm[e], up[e], down[e], xg[e], gw[e], cdt) for e in range(E)])
        return fsp.combine_stacked(h, tok, ys), aux

    def new(w, h, norm, up, down):
        xe, gw, tok, slot, aux, load = fsp.route2(w, h, x, cfg, norm.astype(F32))
        ys = jnp.stack([fsp.apply2(up[e], down[e], xe[e], gw[e], cdt) for e in range(E)])
        return fsp.combine2(h, ys.reshape(-1, d), slot), aux

    ho, ao = jax.jit(old)(w, h, norm, up, down)
    hn, an = jax.jit(new)(w, h, norm, up, down)
    same = bool(np.array_equal(np.asarray(ho, np.float32), np.asarray(hn, np.float32))) and float(ao) == float(an)
    ct = jnp.asarray(g.standard_normal(h.shape), cdt)
    lossf = lambda f: (lambda *a: (lambda r: jnp.sum(r[0].astype(F32) * ct.astype(F32)) + 0.37 * r[1])(f(*a)))
    go = jax.jit(jax.grad(lossf(old), argnums=(0, 1, 2, 3, 4)))(w, h, norm, up, down)
    gn = jax.jit(jax.grad(lossf(new), argnums=(0, 1, 2, 3, 4)))(w, h, norm, up, down)
    rel = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max() / (np.abs(np.asarray(b, np.float64)).max() + 1e-30))
    errs = [rel(a, b) for a, b in zip(gn, go)]
    print(f"{dtype} cap={cap}: вперед побітово {same}; град. w/h/norm/up/down відн. {['%.1e' % e for e in errs]}")
    return same, errs


ok = True
for dt in ("f32", "bf16"):
    for cap in (1.0, 0.5, 2.0):
        s, e = run(dt, cap)
        tol = 1e-5 if dt == "f32" else 2e-2
        ok &= s and max(e) < tol
assert ok
print("OK")
