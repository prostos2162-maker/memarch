"""block_ref == dense_ref (значення і градієнти), f32 і bf16. Запуск: python tests/test_attn_block.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import attn
for dt, tol in ((jnp.float32, 2e-5), (jnp.bfloat16, 2e-2)):
    for (T, w, r) in ((256, 64, 2), (256, 64, 1), (384, 128, 4), (512, 64, 2)):
        ks = jax.random.split(jax.random.PRNGKey(T + w + r), 3)
        q, k, v = (jax.random.normal(kk, (2, 3, T, 16)).astype(dt) for kk in ks)
        a = attn.dense_ref(q, k, v, w); b = attn.block_ref(q, k, v, w, r)
        e = float(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32)).max())
        f = lambda fn: jax.grad(lambda q, k, v: (fn(q, k, v).astype(jnp.float32) ** 2).sum(), (0, 1, 2))(q, k, v)
        ga, gb = f(lambda *x: attn.dense_ref(*x, w)), f(lambda *x: attn.block_ref(*x, w, r))
        eg = max(float(jnp.abs(x.astype(jnp.float32) - y.astype(jnp.float32)).max() / (jnp.abs(x.astype(jnp.float32)).max() + 1e-9)) for x, y in zip(ga, gb))
        print(f"{dt.__name__} T={T} w={w} r={r}: max|Δвихід| {e:.2e}, відн. Δград {eg:.2e}")
        assert e < tol and eg < tol * 10
print("OK")
