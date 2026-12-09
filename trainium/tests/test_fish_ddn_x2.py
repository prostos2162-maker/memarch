"""fish_ddn_x2: d_down з правим операндом hi+lo bf16 проти f64 і проти f32/x3 (CPU, форми d=2560-подібні)."""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from trn import fishsplit as fsp
BF, F32 = jnp.bfloat16, jnp.float32
r = np.random.default_rng(3)
n, d, hf = 4096, 256, 512
xe = jnp.asarray(r.standard_normal((n, d)), BF)
up = jnp.asarray(r.standard_normal((d, hf)) / 16, BF)
dn = jnp.asarray(r.standard_normal((hf, d)) / 22, BF)
gw = jnp.asarray(r.random(n), F32); sc = jnp.asarray(0.3 + 0.7 * r.random(n), F32)
dy = jnp.asarray(r.standard_normal((n, d)), BF)
r1 = jax.nn.relu(jnp.dot(xe, up, preferred_element_type=F32).astype(BF))
ye = jnp.dot(r1 * r1, dn, preferred_element_type=F32)
r2 = np.asarray(r1 * r1, np.float64)
ref = r2.T @ (np.asarray(dy, np.float64) * (np.asarray(gw, np.float64) * np.asarray(sc, np.float64))[:, None])
out = {}
for name, kw in (("f32", {}), ("x3", dict(ddn_x3=True)), ("x2", dict(ddn_x3=True, ddn_parts=2)), ("x1", dict(ddn_x3=True, ddn_parts=1)), ("f8lo", dict(ddn_x3=True, ddn_parts=8))):
    res = fsp.apply2_bwd_full_precision(up, dn, xe, gw, r1, dy, BF, sc, ye=ye, **kw)
    ddn = np.asarray(res[1], np.float64)
    out[name] = float(np.linalg.norm(ddn - ref) / np.linalg.norm(ref))
# до округлення в bf16 (тип параметра) — через f32 dot напряму
print("d_down відн. L2 після →bf16 (тип ваги):", {k: f"{v:.3e}" for k, v in out.items()})
assert out["x2"] <= out["f32"] * 1.01 + 1e-9, out
assert out["f8lo"] <= out["f32"] * 1.02 + 1e-9, out
print("OK")

# fish_da_fold: похибка d_up / dnorm проти f64 (шар 0, dnorm_of), з fish_ddn_x1
nrm = jnp.asarray(0.5 + r.random(d), BF)
up64, xe64 = np.asarray(up, np.float64), np.asarray(xe, np.float64)
rw = np.asarray(gw, np.float64) * np.asarray(sc, np.float64)
dr2 = (np.asarray(dy, np.float64) * rw[:, None]) @ np.asarray(dn, np.float64).T
da64 = np.where(np.asarray(r1, np.float64) > 0, dr2 * 2 * np.asarray(r1, np.float64), 0)
dup64 = xe64.T @ da64
for name, kw in (("base", {}), ("fold", dict(da_fold=True))):
    res = fsp.apply2_bwd_full_precision(up, dn, xe, gw, r1, dy, BF, sc, ye=ye, ddn_x3=True, ddn_parts=1, dnorm_of=nrm, **kw)
    e = float(np.linalg.norm(np.asarray(res[0], np.float64) - dup64) / np.linalg.norm(dup64))
    print("d_up відн. L2", name, f"{e:.3e}")
