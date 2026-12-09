"""RBF=1: FP8-бекворд лінійних шарів стовбура (nki.simulate) проти XLA-еталона (без прапорця). WSL /opt/ncc/bin/python."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("NEURON_LOGICAL_NC_CONFIG", "2")
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import trunk_nki as tn

r = np.random.default_rng(0)
T, H, hd = 1024, 2, 256
D = H * hd
bf = lambda a: jnp.asarray(a, jnp.bfloat16)
x = bf(r.standard_normal((1, T, D)))
nw = bf(1 + 0.1 * r.standard_normal(D))
wu = bf(r.standard_normal((2 * D, D)) / np.sqrt(D))
wd = bf(r.standard_normal((D, 2 * D)) / np.sqrt(2 * D))
wq = bf(r.standard_normal((3 * D, D)) / np.sqrt(D))
wo = bf(r.standard_normal((D, D)) / np.sqrt(D))
a4 = bf(r.standard_normal((1, H, T, hd)))
rel = lambda a, b: float(jnp.linalg.norm((a.astype(jnp.float32) - b.astype(jnp.float32)).ravel()) /
                         (jnp.linalg.norm(b.astype(jnp.float32).ravel()) + 1e-30))
cases = {
    "up_relu2": (lambda x_, n_, w_: tn.trunk_rmsnorm_linear_fp8_nki(x_, n_, w_, True), (x, nw, wu)),
    "qkv_lin": (lambda x_, n_, w_: tn.trunk_rmsnorm_linear_fp8_nki(x_, n_, w_, False), (x, nw, wq)),
    "down_res": (lambda h_, x_, w_: tn.trunk_linear_res_fp8_nki(h_, x_, w_), (bf(r.standard_normal((1, T, 2 * D))), x, wd)),
    "qkv_rope": (lambda x_, n_, w_: tn.trunk_qkv_rope_fp8_nki(x_, n_, w_, H, hd, 10000.0, 0.0, True, 3.0), (x, nw, wq)),
    "o_ht": (lambda a_, x_, w_: tn.trunk_o_res_ht_fp8_nki(a_, x_, w_), (a4, x, wo)),
}
bad = 0
for name, (f, args) in cases.items():
    res = {}
    for flag in ("0", "1"):
        os.environ["RBF"] = flag
        with tn.simulate_nki():
            y, pb = jax.vjp(f, *args)
            gy = jax.tree_util.tree_map(lambda t: bf(r.standard_normal(t.shape) * 1e-4), y) if flag == "0" else gy_
            gy_ = gy
            res[flag] = pb(gy)
    errs = [rel(a, b) for a, b in zip(res["1"], res["0"])]
    print(name, " ".join(f"{e:.3e}" for e in errs))
    bad += any(e > 0.08 for e in errs)
print("PASS" if not bad else "FAIL")
