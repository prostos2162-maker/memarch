"""NKI-ядро фішки: паритет nki.simulate (малі форми тієї самої будови) проти fishsplit.apply2_fwd_with_r1."""
import os, sys
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp, nki
from trn import fishsplit as fsp, fish_nki as fk

BF, F32 = jnp.bfloat16, jnp.float32


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b)) / max(1e-30, np.max(np.abs(b))))


def fwd(El=2, D=1024, HF=1024, N=1024, seed=0):
    r = np.random.default_rng(seed)
    xe = jnp.asarray(r.standard_normal((El, N, D)), BF)
    up = jnp.asarray(r.standard_normal((El, D, HF)) / 16, BF)
    dn = jnp.asarray(r.standard_normal((El, HF, D)) / 20, BF)
    gw = jnp.asarray(r.random((El, N)), F32)
    xT = np.asarray(jnp.swapaxes(xe, 1, 2))
    gwT = np.asarray(gw).reshape(El, N // 128, 128).transpose(0, 2, 1).copy()
    kern = fk.fwd_ffn_tm if os.environ.get("TM") == "1" else fk.fwd_ffn
    y, ye, r1T = nki.simulate(kern.kernel[El])(xT, np.asarray(up), np.asarray(dn), gwT)
    if os.environ.get("TM") == "1":
        r1T = np.swapaxes(np.asarray(r1T), 1, 2)
    for j in range(El):
        ry, rr1, rye = fsp.apply2_fwd_with_r1(up[j], dn[j], xe[j], gw[j], BF, return_ye=True)
        a1, b1 = np.asarray(r1T[j]).T.astype(np.float32), np.asarray(rr1, np.float32)
        nd = int(np.sum(a1 != b1))
        print(f"r1 різних {nd} з {a1.size}, max rel {rel(a1, b1):.1e}")
        assert nd <= a1.size * 1e-3, "r1"
        # a = xe·up у f32 (PSUM) — порядок сум інший, ніж у XLA:CPU → поодинокі r1 на межі округлення bf16 (1 ulp).
        # Далі — від r1 самого ядра: ye = bf16(r1²)·down у f64 і y = ye·gw.
        r2k = np.asarray(jnp.asarray(a1, BF) * jnp.asarray(a1, BF), np.float64)
        ye_k = r2k @ np.asarray(dn[j], np.float64)
        e1, e2 = rel(ye[j], ye_k), rel(y[j], ye_k * np.asarray(gw[j], np.float64)[:, None])
        print(f"fwd e{j}: ye rel(f64 від r1 ядра) {e1:.1e}, y {e2:.1e}; проти XLA ye {rel(ye[j], rye):.1e}")
        assert e1 < 1e-5 and e2 < 1e-5


if __name__ == "__main__":
    fwd()
    print("OK")


def bwd(El=2, D=512, HF=1024, N=512, seed=1):
    r = np.random.default_rng(seed)
    xe = jnp.asarray(r.standard_normal((El, N, D)), BF)
    up = jnp.asarray(r.standard_normal((El, D, HF)) / 16, BF)
    dn = jnp.asarray(r.standard_normal((El, HF, D)) / 20, BF)
    dy = jnp.asarray(r.standard_normal((El, N, D)), BF)
    rw = jnp.asarray(r.random((El, N)), F32)
    r1 = jnp.stack([jax.nn.relu(jnp.dot(xe[j], up[j], preferred_element_type=F32).astype(BF)) for j in range(El)])
    rwT = np.asarray(rw).reshape(El, N // 128, 128).transpose(0, 2, 1).copy()
    dup = nki.simulate(fk.bwd_dup.kernel[El])(np.asarray(jnp.swapaxes(dy, 1, 2)), np.asarray(jnp.swapaxes(dn, 1, 2)),
                                              np.asarray(r1), rwT, np.asarray(xe))
    for j in range(El):
        dr2 = jnp.dot(dy[j], dn[j].T, preferred_element_type=F32) * rw[j][:, None]
        da = jnp.where(r1[j] > 0, dr2.astype(BF) * (2 * r1[j]), 0).astype(BF)
        ref = np.asarray(xe[j], np.float64).T @ np.asarray(da, np.float64)
        e1 = rel(dup[j], ref)
        print(f"bwd_dup e{j}: dup rel (f64 від da XLA) {e1:.1e}")
        assert e1 < 1e-2


if __name__ == "__main__" and os.environ.get("BWD") == "1":
    bwd()
    print("OK bwd")


def bwd_glue(El=2, D=512, HF=1024, N=512, seed=2):
    """Контракт meshstep2 (fish_nki_dup): rw = gw·межа, dyT/dnT, dnorm = Σ_h up·dup / norm — проти
    fishsplit.apply2_bwd_full_precision(dnorm_of=norm) (XLA-шлях шару 0)."""
    r = np.random.default_rng(seed)
    xe = jnp.asarray(r.standard_normal((El, N, D)), BF)
    up = jnp.asarray(r.standard_normal((El, D, HF)) / 16, BF)
    dn = jnp.asarray(r.standard_normal((El, HF, D)) / 20, BF)
    dy = jnp.asarray(r.standard_normal((El, N, D)), BF)
    gw = jnp.asarray(r.random((El, N)), F32); sc = jnp.asarray(0.3 + 0.7 * r.random((El, N)), F32)
    nrm = jnp.asarray(0.5 + r.random((El, D)), BF)
    r1 = jnp.stack([jax.nn.relu(jnp.dot(xe[j], up[j], preferred_element_type=F32).astype(BF)) for j in range(El)])
    ye = jnp.stack([jnp.dot(r1[j] * r1[j], dn[j], preferred_element_type=F32) for j in range(El)])
    rw = gw * sc
    rwT = np.asarray(rw).reshape(El, N // 128, 128).transpose(0, 2, 1).copy()
    dup_f = nki.simulate(fk.bwd_dup.kernel[El])(np.asarray(jnp.swapaxes(dy, 1, 2)), np.asarray(jnp.swapaxes(dn, 1, 2)),
                                                np.asarray(r1), rwT, np.asarray(xe))
    dup_f = jnp.asarray(dup_f)
    dnp = jnp.sum(up.astype(F32) * dup_f, axis=-1)
    nf = nrm.astype(F32)
    dnorm = jnp.where(nf != 0, dnp / jnp.where(nf != 0, nf, 1.0), 0.0)
    for j in range(El):
        ref = fsp.apply2_bwd_full_precision(up[j], dn[j], xe[j], gw[j], r1[j], dy[j], BF, sc[j], ye=ye[j], ddn_x3=True,
                                            ddn_parts=1, dnorm_of=nrm[j])
        e_up = float(np.linalg.norm(np.asarray(dup_f[j].astype(BF), np.float64) - np.asarray(ref[0], np.float64))
                     / np.linalg.norm(np.asarray(ref[0], np.float64)))
        e_n = rel(dnorm[j], ref[2])
        print(f"glue e{j}: d_up відн. L2 проти XLA {e_up:.1e}, dnorm max rel {e_n:.1e}")
        assert e_up < 5e-3 and e_n < 5e-3


if __name__ == "__main__" and os.environ.get("BWD") == "1":
    bwd_glue()
    print("OK glue")


def bwd_ddn(El=2, D=512, HF=1024, N=512, seed=3):
    r = np.random.default_rng(seed)
    xe = jnp.asarray(r.standard_normal((El, N, D)), BF)
    up = jnp.asarray(r.standard_normal((El, D, HF)) / 16, BF)
    dn = jnp.asarray(r.standard_normal((El, HF, D)) / 20, BF)
    dy = jnp.asarray(r.standard_normal((El, N, D)), BF)
    rw = jnp.asarray(r.random((El, N)), F32)
    right = (dy.astype(F32) * rw[:, :, None]).astype(BF)
    r1 = jnp.stack([jax.nn.relu(jnp.dot(xe[j], up[j], preferred_element_type=F32).astype(BF)) for j in range(El)])
    rwT = np.asarray(rw).reshape(El, N // 128, 128).transpose(0, 2, 1).copy()
    dup, ddnT = nki.simulate(fk.bwd_dup_ddn.kernel[El])(np.asarray(jnp.swapaxes(dy, 1, 2)), np.asarray(jnp.swapaxes(dn, 1, 2)),
                                                         np.asarray(r1), rwT, np.asarray(xe), np.asarray(right))
    for j in range(El):
        ref = np.asarray(r1[j] * r1[j], np.float64).T @ np.asarray(right[j], np.float64)     # (HF, D)
        e1 = rel(np.asarray(ddnT[j]).T, ref)
        print(f"bwd_ddn e{j}: d_down rel (f64) {e1:.1e}")
        assert e1 < 1e-5


if __name__ == "__main__" and os.environ.get("BWD") == "1":
    bwd_ddn()
    print("OK ddn")


def bwd_f8(El=2, D=512, HF=1024, N=512, seed=4):
    """NKI bwd_dup8 (fp8, double_row) проти XLA-еталона fishsplit.dup_f8_ref (та сама арифметика)."""
    import ml_dtypes
    r = np.random.default_rng(seed)
    xe = jnp.asarray(r.standard_normal((El, N, D)), BF)
    up = jnp.asarray(r.standard_normal((El, D, HF)) / 16, BF)
    dn = jnp.asarray(r.standard_normal((El, HF, D)) / 20, BF)
    dy = jnp.asarray(r.standard_normal((El, N, D)) * 1e-3, BF)
    rw = jnp.asarray(r.random((El, N)), F32)
    r1 = jnp.stack([jax.nn.relu(jnp.dot(xe[j], up[j], preferred_element_type=F32).astype(BF)) for j in range(El)])
    args = [[] for _ in range(7)]
    for j in range(El):
        s_t, s_dn, sx, S = fsp.dup_f8_scales(up[j], dn[j], xe[j], dy[j], rw[j])
        args[0].append(np.asarray((dy[j].astype(F32) * s_t).astype(fsp.F8)).T)
        args[1].append(np.asarray((dn[j].astype(F32) * s_dn).astype(fsp.F8)).T)
        args[2].append(np.asarray(r1[j]))
        rwp = np.asarray(rw[j][:, None] / (s_t * s_dn))[:, 0]
        args[3].append(rwp.reshape(N // 128, 128).T)
        args[4].append(np.asarray((xe[j].astype(F32) * sx).astype(fsp.F8)))
        args[5].append(np.full((128, 1), float(S), np.float32))
        args[6].append(np.asarray(1.0 / (sx[0] * S)).reshape(D // 128, 128).T)
    args = [np.ascontiguousarray(np.stack(a)) for a in args]
    dup = nki.simulate(fk.bwd_dup8.kernel[El])(*args)
    for j in range(El):
        ref = fsp.dup_f8_ref(up[j], dn[j], xe[j], r1[j], dy[j], rw[j], BF)
        e1 = float(np.linalg.norm(np.asarray(dup[j], np.float64) - np.asarray(ref, np.float64)) / np.linalg.norm(np.asarray(ref, np.float64)))
        print(f"bwd_f8 e{j}: dup відн. L2 проти XLA-еталона {e1:.1e}")
        assert e1 < 2e-2


if __name__ == "__main__" and os.environ.get("BWD") == "8":
    bwd_f8()
    print("OK f8")


def bwd_da(El=2, D=512, HF=1024, N=512, seed=3):
    """fish_nki_dx: bwd_dup_da віддає ті самі dup, що bwd_dup, і da — побітово як XLA-шлях (apply2_bwd_full_precision)."""
    r = np.random.default_rng(seed)
    xe = jnp.asarray(r.standard_normal((El, N, D)), BF)
    up = jnp.asarray(r.standard_normal((El, D, HF)) / 16, BF)
    dn = jnp.asarray(r.standard_normal((El, HF, D)) / 20, BF)
    dy = jnp.asarray(r.standard_normal((El, N, D)), BF)
    rw = jnp.asarray(r.random((El, N)), F32)
    r1 = jnp.stack([jax.nn.relu(jnp.dot(xe[j], up[j], preferred_element_type=F32).astype(BF)) for j in range(El)])
    rwT = np.asarray(rw).reshape(El, N // 128, 128).transpose(0, 2, 1).copy()
    args = (np.asarray(jnp.swapaxes(dy, 1, 2)), np.asarray(jnp.swapaxes(dn, 1, 2)), np.asarray(r1), rwT, np.asarray(xe))
    dup0 = nki.simulate(fk.bwd_dup.kernel[El])(*args)
    dup, da = nki.simulate(fk.bwd_dup_da.kernel[El])(*args)
    assert np.array_equal(np.asarray(dup), np.asarray(dup0)), "dup"
    for j in range(El):
        dr2 = jnp.dot(dy[j], dn[j].T, preferred_element_type=F32) * rw[j][:, None]
        da_x = jnp.where(r1[j] > 0, dr2.astype(BF) * (2 * r1[j]), 0).astype(BF)
        a, b = np.asarray(jnp.asarray(da[j]).astype(F32)), np.asarray(da_x.astype(F32))
        nd = int(np.sum(a != b))
        print(f"bwd_dup_da e{j}: da різних {nd} з {a.size} (порядок сум PSUM), max rel {rel(a, b):.1e}")
        assert nd <= a.size * 2e-3 and rel(a, b) < 2e-2


if __name__ == "__main__" and os.environ.get("BWD") == "1":
    bwd_da()
    print("OK bwd_da")
