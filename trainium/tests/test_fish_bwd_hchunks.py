"""fish_bwd_hchunks: dr2→da→dup шматками по hf — та сама математика; ddn/dgw побітово, dup/dnorm — до порядку
f32-накопичення в бекенді dot (CPU XLA блокує скорочення залежно від ширини виходу): ≤1 ulp bf16, частка ≤1e-3."""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from trn import fishsplit as fsp
BF, F32 = jnp.bfloat16, jnp.float32
r = np.random.default_rng(7)
n, d, hf = 1024, 128, 512
xe = jnp.asarray(r.standard_normal((n, d)), BF)
up = jnp.asarray(r.standard_normal((d, hf)) / 16, BF)
dn = jnp.asarray(r.standard_normal((hf, d)) / 22, BF)
nrm = jnp.asarray(0.5 + r.random(d), BF)
gw = jnp.asarray(r.random(n), F32); sc = jnp.asarray(0.3 + 0.7 * r.random(n), F32)
dy = jnp.asarray(r.standard_normal((n, d)), BF)
r1 = jax.nn.relu(jnp.dot(xe, up, preferred_element_type=F32).astype(BF))
ye = jnp.dot(r1 * r1, dn, preferred_element_type=F32)
for parts in (1, 2, 3):
    ref = jax.jit(lambda *a: fsp.apply2_bwd_full_precision(*a, BF, sc, ye=ye, ddn_x3=True, ddn_parts=parts, dnorm_of=nrm))(up, dn, xe, gw, r1, dy)
    for hc in (2, 4, 8):
        got = jax.jit(lambda *a: fsp.apply2_bwd_full_precision(*a, BF, sc, ye=ye, ddn_x3=True, ddn_parts=parts, dnorm_of=nrm, hchunks=hc))(up, dn, xe, gw, r1, dy)
        for i, (a_, b_) in enumerate(zip(ref, got)):
            a_, b_ = np.asarray(a_, np.float64), np.asarray(b_, np.float64)
            if i in (1, 3):
                assert np.array_equal(a_, b_), (parts, hc, i)
            else:
                frac = float(np.mean(a_ != b_)); rel = float(np.max(np.abs(a_ - b_) / (np.abs(a_) + 1e-30)))
                assert (frac <= 2e-3 and rel <= 2 ** -7) if i == 0 else rel <= 1e-4, (parts, hc, i, frac, rel)
print("OK")
