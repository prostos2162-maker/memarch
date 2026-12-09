"""fish_ddn_x3: точний розклад f32 → 3×bf16 і d_down проти f64-еталона (CPU)."""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import numpy as np
from trn import fishsplit as fsp

F32, BF = jnp.float32, jnp.bfloat16


def main():
    rng = np.random.default_rng(0)
    # 1) розклад точний: hi+mid+lo == v (у f64) для широкого діапазону величин
    v = (rng.standard_normal(200000) * np.exp(rng.uniform(-30, 30, 200000))).astype(np.float32)
    hi, mid, lo = fsp.split_f32_bf16x3(jnp.asarray(v))
    back = np.asarray(hi, np.float64) + np.asarray(mid, np.float64) + np.asarray(lo, np.float64)
    assert np.array_equal(back, v.astype(np.float64)), "split not exact"

    R, d, hf = 1024, 256, 384
    up = jnp.asarray(rng.standard_normal((d, hf)) * 0.05, BF)
    down = jnp.asarray(rng.standard_normal((hf, d)) * 0.05, BF)
    xe = jnp.asarray(rng.standard_normal((R, d)), BF)
    gw = jnp.asarray(rng.uniform(0.05, 1.0, R), F32)
    dy = jnp.asarray(rng.standard_normal((R, d)) * 1e-3, BF)
    scale = jnp.asarray(rng.uniform(0.3, 1.0, R), F32)
    a = jnp.dot(xe, up, preferred_element_type=F32).astype(BF)
    r1 = jax.nn.relu(a)
    worst = {}
    for sc in (None, scale):
        base = fsp.apply2_bwd_full_precision(up, down, xe, gw, r1, dy, BF, sc)
        new = fsp.apply2_bwd_full_precision(up, down, xe, gw, r1, dy, BF, sc, ddn_x3=True)
        for i in (0, 2, 3):  # dup, dxe, dgw — без змін
            assert np.array_equal(np.asarray(base[i]), np.asarray(new[i])), i
        # f64-еталон d_down = r2ᵀ·(dy·s·gw), r2 = bf16(r1·r1)
        r2 = np.asarray((r1 * r1).astype(F32), np.float64)
        w = np.asarray(gw, np.float64) * (1.0 if sc is None else np.asarray(sc, np.float64))
        ref = r2.T @ (np.asarray(dy, np.float64) * w[:, None])
        # порівнюємо до кінцевого округлення в bf16: f32-накопичення
        for tag, ddn in (("f32", base[1]), ("x3", new[1])):
            err = np.abs(np.asarray(ddn, np.float64) - ref) / (np.abs(ref).max())
            worst[(tag, sc is None)] = float(err.max())
        # точність до приведення: знімаємо f32 до bf16 через внутрішні частини
        right = (dy.astype(F32) * (sc[:, None] if sc is not None else 1.0)) * gw[:, None]
        h, m, l = fsp.split_f32_bf16x3(right)
        dims = (((0,), (0,)), ((), ()))
        x3 = (jax.lax.dot_general(r1 * r1, l, dims, preferred_element_type=F32)
              + jax.lax.dot_general(r1 * r1, m, dims, preferred_element_type=F32)
              + jax.lax.dot_general(r1 * r1, h, dims, preferred_element_type=F32))
        f32 = jax.lax.dot_general((r1 * r1).astype(F32), right, dims, preferred_element_type=F32)
        e_x3 = float(np.abs(np.asarray(x3, np.float64) - ref).max() / np.abs(ref).max())
        e_f32 = float(np.abs(np.asarray(f32, np.float64) - ref).max() / np.abs(ref).max())
        print(f"scale={'yes' if sc is not None else 'no '} pre-cast rel err vs f64: x3 {e_x3:.3e}  f32 {e_f32:.3e}")
        assert e_x3 <= 2 * e_f32 + 1e-9, (e_x3, e_f32)
    print("post-bf16 rel err vs f64:", {f"{k[0]}{'' if k[1] else '+scale'}": f"{v:.3e}" for k, v in worst.items()})
    for s in (True, False):
        assert worst[("x3", s)] <= worst[("f32", s)] * 1.01 + 1e-9
    print("OK")


if __name__ == "__main__":
    main()
