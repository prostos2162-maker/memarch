"""RBW=1: NKI-бекворд Flash-RoPE Read (trunk_bwd_nki) проти XLA f32-еталона (_rope_blk_ref_out), nki.simulate."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import trunk_nki as tn

T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
H, hd, Q, A, W, SPAN = 2, 256, 1024, 1024, 64, 8
r = np.random.default_rng(0)
bf = lambda a: jnp.asarray(a, jnp.bfloat16)
qr = bf(r.standard_normal((1, H, T, hd)))
kr = bf(r.standard_normal((1, H, T, hd)))
v = bf(r.standard_normal((1, H, T, hd)))
own = jnp.asarray((np.arange(T) // SPAN)[None], jnp.int32)
own_eff = jnp.where(own < A, own, A)
a_base, own_rel, ok_far = tn.rope_read_v5_prep(own, own_eff, None, A, T)
sc = 1.0 / 16
rel = lambda a, b: float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel()) /
                         (jnp.linalg.norm(b.astype(jnp.float32).ravel()) + 1e-30))
bad = 0
for ni in range(T // Q):
    off = ni * Q
    bm = np.full((H, Q, A), -1e20, np.float32)
    for h in range(H):
        for i in range(Q):
            na = max(1, (off + i - W) // SPAN)
            sel = r.choice(na, size=min(4, na), replace=False)
            bm[h, i, sel] = r.standard_normal(len(sel)) * 2
    bm = jnp.asarray(bm)
    qb = qr[:, :, off:off + Q]
    g = bf(r.standard_normal((1, H, Q, hd)))
    res = {}
    for flag in ("0", "1"):
        os.environ["RBW"] = flag
        with tn.simulate_nki():
            f = lambda q_, k_, v_, b_: tn.rope_read_v5_blk_nki(q_, k_, v_, b_, a_base, own_rel, ok_far, own_eff,
                                                               off, A, W, (0, 1), sc)[0]
            o, pb = jax.vjp(f, qb, kr, v, bm)
            res[flag] = (o,) + tuple(pb(g))
    names = ("o", "dq", "dk", "dv", "dbm")
    errs = [rel(a, b) for a, b in zip(res["1"], res["0"])]
    sel = jnp.asarray(bm) > -1e19
    e_sel = rel(jnp.where(sel, res["1"][4], 0), jnp.where(sel, res["0"][4], 0))
    print(f"blk {ni}:", " ".join(f"{n}={e:.3e}" for n, e in zip(names, errs)), f"dbm_sel={e_sel:.3e}")
    bad += any(e > 3e-2 for e in errs[:4]) or e_sel > 3e-2
print("PASS" if not bad else "FAIL")
