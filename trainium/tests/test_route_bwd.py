"""RBW=1: розріджений бекворд маршрутизації троса (trunk_nki._route_bwd_sparse) проти VJP _rope_route_blk_ref."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import trunk_nki as tn

H, Q, A, L, K, hd = 2, 256, 512, 8, 4, 256
r = np.random.default_rng(0)
bf = lambda a: jnp.asarray(a, jnp.bfloat16)
q0 = bf(r.standard_normal((1, H, Q, hd)))
kl = bf(r.standard_normal((1, H, L * A, hd)))
off = 4096
nx = jnp.asarray(np.sort(r.integers(0, off + Q, A)).astype(np.float32))[None]
z = jnp.zeros((1, A), jnp.float32); zq = jnp.zeros((Q, 1), jnp.float32)
for sc_, rs in ((1 / 16, 1.0), (1 / 16, 0.5)):
    f = lambda a, b: tn._rope_route_blk_ref(a, b, nx, z, zq, A, A, L, K, off, True, rs, False, sc_)
    bm, pb = jax.vjp(f, q0, kl)
    g = jnp.where(bm > -1e19, jnp.asarray(r.standard_normal(bm.shape), jnp.float32), 0.0)
    d0 = pb(g)
    d1 = tn._route_bwd_sparse(q0, kl, g, A, L, K, sc_, rs)
    rel = lambda a, b: float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel()) /
                             (jnp.linalg.norm(b.astype(jnp.float32).ravel()) + 1e-30))
    print("dq0", rel(d1[0], d0[0]), "dkl", rel(d1[1], d0[1]))
