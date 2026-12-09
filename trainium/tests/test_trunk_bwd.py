"""RBW=1: NKI-бекворд уваги стовбура (ядро хвоста + m, 1/l з ядра вперед) проти f32 XLA-еталона (block_attn).
WSL: NEURON_LOGICAL_NC_CONFIG=2 /opt/ncc/bin/python tests/test_trunk_bwd.py [T] [window] [tailenv: v6|none]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ.setdefault("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
os.environ["JAX_PLATFORMS"] = "cpu"
T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
WN = int(sys.argv[2]) if len(sys.argv) > 2 else 512
TE = sys.argv[3] if len(sys.argv) > 3 else "v6"
if TE == "v6":
    from trn import bench2
    os.environ.update(bench2.TAIL_ENV_V6)
os.environ["RBW"] = "1"
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import trunk_nki, attn

H, hd = 2, 256
r = np.random.default_rng(0)
mk = lambda: jnp.asarray(r.standard_normal((1, H, T, hd)) * 1.5, jnp.bfloat16)
q, k, v = mk(), mk(), mk()
g = jnp.asarray(r.standard_normal((1, H, T, hd)), jnp.bfloat16)
rr = 4 if (WN % 4 == 0 and T % (WN // 4) == 0) else 2
ref = lambda a, b, c: attn.block_attn(a, b, c, WN, rr, "f32", True)
o0, pb0 = jax.vjp(ref, q, k, v)
d0 = pb0(g)
with trunk_nki.simulate_nki():
    o1, pb1 = jax.vjp(lambda a, b, c: trunk_nki.trunk_local_attn_nki(a, b, c, WN), q, k, v)
    d1 = pb1(g)
rel = lambda a, b: float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel()) /
                         (jnp.linalg.norm(b.astype(jnp.float32).ravel()) + 1e-30))
print("o rel", rel(o1, o0))
for n, a, b in zip("qkv", d1, d0):
    print(f"d{n} rel {rel(a, b):.3e}")
ok = rel(o1, o0) < 1e-2 and all(rel(a, b) < 2e-2 for a, b in zip(d1, d0))
print("PASS" if ok else "FAIL")
