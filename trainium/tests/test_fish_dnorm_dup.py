"""--fish_dnorm_dup: градієнт norm шару 0 з d_up (без матмулу d_xe). CPU.

1) точність: d_norm проти f64-еталона Σ_n xg·(da·upᵀ) — нова формула не гірша за наявну (d_xe округлено до bf16);
2) сітка W=2, El=2: fish_bwd_first з прапорцем — up/down/роутер побітово ті самі, norm у межах округлення bf16."""
import dataclasses
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from trn import fishsplit as fsp

F32, BF = jnp.float32, jnp.bfloat16


def precision():
    rng = np.random.default_rng(5)
    worst_old, worst_new = 0.0, 0.0
    for trial in range(6):
        n, d, hf = 256, 64, 192
        xg = rng.standard_normal((n, d)).astype(np.float32)
        norm = (1.0 + 0.3 * rng.standard_normal(d)).astype(np.float32)
        if trial == 5:
            norm[:8] = rng.choice([1e-3, -2e-2, 7.0], 8)            # малі/великі/від'ємні norm
        norm_b = jnp.asarray(norm, BF)
        up = jnp.asarray(rng.standard_normal((d, hf)) / 8, BF)
        down = jnp.asarray(rng.standard_normal((hf, d)) / 12, BF)
        xe = (jnp.asarray(xg) * norm_b.astype(F32)).astype(BF)
        gw = jnp.asarray(rng.random(n), F32)
        sc = jnp.asarray(0.5 + rng.random(n), F32)
        dy = jnp.asarray(rng.standard_normal((n, d)), BF)
        a = jnp.dot(xe, up, preferred_element_type=F32)
        r1 = jax.nn.relu(a.astype(BF))
        ye = jnp.dot(r1 * r1, down, preferred_element_type=F32)
        old = fsp.apply2_bwd_full_precision(up, down, xe, gw, r1, dy, BF, sc, ye=ye)
        new = fsp.apply2_bwd_full_precision(up, down, xe, gw, r1, dy, BF, sc, ye=ye, dnorm_of=norm_b)
        for i in (0, 1, 3):
            assert np.asarray(old[i]).tobytes() == np.asarray(new[i]).tobytes()
        # f64-еталон від тих самих da (da — bf16 у самій моделі)
        dr2 = np.asarray(jnp.dot(dy, down.T, preferred_element_type=F32)) * np.asarray(gw * sc)[:, None]
        r1n = np.asarray(r1, np.float64)
        da = np.where(r1n > 0, np.asarray(jnp.asarray(dr2, F32).astype(BF), np.float64) * np.asarray(
            (jnp.asarray(2, BF) * r1), np.float64), 0.0)
        da = np.asarray(jnp.asarray(da, F32).astype(BF), np.float64)   # da у моделі — cdt
        ref = np.sum(xg.astype(np.float64) * (da @ np.asarray(up, np.float64).T), 0)
        old_dn = np.sum(np.asarray(old[2], np.float64) * xg, 0)
        new_dn = np.asarray(new[2], np.float64)
        sc_ = np.max(np.abs(ref))
        eo, en = np.max(np.abs(old_dn - ref)) / sc_, np.max(np.abs(new_dn - ref)) / sc_
        worst_old, worst_new = max(worst_old, eo), max(worst_new, en)
        print(f"trial {trial}: rel err old(dxe→bf16) {eo:.2e}  new(Σ up·dup/norm) {en:.2e}")
    assert worst_new <= worst_old * 1.5 + 1e-7, (worst_new, worst_old)
    return worst_old, worst_new


def mesh_parity():
    from memarch_jax import model
    from jax.sharding import PartitionSpec as P
    from trn import bench_trn as bt, hostprep, main5, meshstep as ms, meshstep2 as ms2
    from trn.bench2 import VARIANTS
    mesh = ms.make_mesh(jax.devices()[:2])
    cfg = bt.make_cfg("small", B=1, T=128, M=2, E=4, hf=96, dtype="bf16",
                      extra=dict(main5.cfg_extra(remind=False), **VARIANTS["t1f_tail_compact"]))
    cfg = dataclasses.replace(cfg, d=64, head_dim=32, V=512, short_v=128, ce_chunk=128, fish_out_cap=1.5,
                              fish_out_cap_p=2.0, fish_out_cap_ref="mid", fish_remat=False, mix_ctx=True,
                              fish_fast_bwd=True, fish_save_ye=True, fish_local_norm=True)
    consts, lt = bt.make_consts(cfg)
    params = model.init_params(jax.random.PRNGKey(9), cfg, lt)
    rng = np.random.default_rng(79)
    xy = rng.integers(4, cfg.V - 1, (2, cfg.T + 1), dtype=np.int32)
    xy[:, cfg.T // 2] = bt.EOS
    prep = hostprep.induct_parallel(xy[:, :-1], cfg.V, consts["lock_bucket"], threads=2)
    xy, prep = ms.put(xy, mesh, P(ms.AX)), ms.put(prep, mesh, P(ms.AX))
    rest = ms.put({k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}, mesh, P())
    fish = params["fish"]
    layer = ms.put({k: (v[:4] if k != "norm" else (v[:4].astype(F32) * (1 + 0.2 * jnp.arange(64) / 64)).astype(v.dtype))
                    for k, v in fish.items()}, mesh, P(ms.AX))
    router = ms.put(params["fish_moe_router"][0].astype(cfg.cdt), mesh, P())
    tau = ms.put(model.init_tau(cfg), mesh, P())
    capr = ms.put(np.array([0.05], np.float32), mesh, P())
    a = ms2.MeshStep2(cfg, consts, mesh)
    b = ms2.MeshStep2(dataclasses.replace(cfg, fish_dnorm_dup=True), consts, mesh)
    h = a.trunk_h(rest, xy, prep, tau)[0]
    fa = a.fish_first(layer, router, h, xy, capr)
    fb = b.fish_first(layer, router, h, xy, capr)
    for u, v in zip(jax.tree.leaves(fa), jax.tree.leaves(fb)):                 # прямий прохід не змінюється
        assert np.asarray(u).tobytes() == np.asarray(v).tobytes()
    dh = ms.put(rng.standard_normal(h.shape).astype(np.float32).astype(h.dtype), mesh, P(ms.AX))
    ga, wa, gna = a.fish_bwd_first(layer, router, h, xy, dh, fa[3])

    def check(name, step, res, bitwise_ud=True):
        g, wr, gn = step.fish_bwd_first(layer, router, h, xy, dh, res)
        errs = {}
        for k in ("up", "down", "norm"):
            u, v = np.asarray(ga[k], np.float64), np.asarray(g[k], np.float64)
            errs[k] = np.max(np.abs(u - v)) / np.max(np.abs(u))
            if bitwise_ud and k != "norm":
                assert np.asarray(ga[k]).tobytes() == np.asarray(g[k]).tobytes(), (name, k)
        errs["router"] = np.max(np.abs(np.asarray(wa, np.float64) - np.asarray(wr, np.float64))) / np.max(np.abs(np.asarray(wa)))
        print(f"{name}: grad rel diff vs fish_local_norm " + " ".join(f"{k} {e:.1e}" for k, e in errs.items()))
        assert max(errs.values()) < 1e-2, errs
        np.testing.assert_array_equal(np.asarray(gna)[:, (0, 2)], np.asarray(gn)[:, (0, 2)]) if bitwise_ud else None

    check("dnorm_dup", b, fb[3])
    # fish_xe_word: xe рахується на ядрі слів і їде cdt; проміжок 0 = xe (ті самі біти, що на ядрі фішки)
    cxe = ms2.MeshStep2(dataclasses.replace(cfg, fish_dnorm_dup=True, fish_xe_word=True), consts, mesh)
    fx = cxe.fish_first(layer, router, h, xy, capr)
    for u, v in zip(jax.tree.leaves(fa[:3]) + list(fa[3][1:]), jax.tree.leaves(fx[:3]) + list(fx[3][1:])):
        # граф роутера інший (all_gather norm на ядрі слів) → XLA:CPU зливає softmax інакше: різниця ≤ округлення f32
        u, v = np.asarray(u, np.float64), np.asarray(v, np.float64)
        assert np.max(np.abs(u - v)) <= 4 * np.finfo(np.float32).eps * max(1.0, np.max(np.abs(u))), u.shape
    xe_ref = (fa[3][0] * layer["norm"][:, None, :].astype(F32)).astype(cfg.cdt)
    assert fx[3][0].dtype == cfg.cdt and np.asarray(fx[3][0]).tobytes() == np.asarray(xe_ref).tobytes()
    check("xe_word", cxe, fx[3], bitwise_ud=False)
    gx = cxe.fish_bwd_first(layer, router, h, xy, dh, fx[3])



if __name__ == "__main__":
    precision()
    mesh_parity()
    print("OK")
