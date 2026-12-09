"""Паритет --fish_fast_bwd на CPU, зокрема передача котангенса між шарами фішок."""
import dataclasses
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from memarch_jax import model
from trn import bench_trn as bt, fishsplit as fsp, hostprep, main5, meshstep as ms, meshstep2 as ms2
from trn.bench2 import VARIANTS


def assert_same_bits(got, ref):
    assert jax.tree.structure(got) == jax.tree.structure(ref)
    for actual, expected in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
        actual, expected = np.asarray(actual), np.asarray(expected)
        assert actual.shape == expected.shape and actual.dtype == expected.dtype
        assert actual.tobytes() == expected.tobytes()


def relative_error(got, ref):
    actual, expected = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    return np.max(np.abs(actual - expected)) / max(1e-30, np.max(np.abs(expected)))


def test_dot_types():
    f32, bf16 = jnp.float32, jnp.bfloat16
    xe = jnp.ones((32, 16), bf16)
    up = jnp.ones((16, 48), bf16)
    down = jnp.ones((48, 16), bf16)
    r1 = jnp.ones((32, 48), bf16)
    gw = jnp.linspace(0, 1, 32, dtype=f32)
    scale = jnp.linspace(1, 0.1, 32, dtype=f32)

    program = jax.make_jaxpr(lambda *a: fsp.apply2_bwd_full_precision(*a[:-1], bf16, a[-1]))(
        up, down, xe, gw, r1, xe, scale)
    dots = [op for op in program.jaxpr.eqns if op.primitive.name == "dot_general"]
    assert [tuple(v.aval.dtype for v in op.invars) for op in dots] == [(f32, f32)] + [(bf16, bf16)] * 3
    assert all(op.outvars[0].aval.dtype == f32 for op in dots)
    assert [v.dtype for v in program.out_avals] == [bf16, bf16, bf16, f32]


def run_mesh(dtype, batch_per_core, cap_on, remat, save_ye, local_norm=False):
    mesh = ms.make_mesh(jax.devices()[:2])
    cfg = bt.make_cfg("small", B=batch_per_core, T=128, M=2, E=4, hf=96, dtype=dtype,
                      extra=dict(main5.cfg_extra(remind=False), **VARIANTS["t1f_tail_compact"]))
    cfg = dataclasses.replace(cfg, d=64, head_dim=32, V=512, short_v=128, ce_chunk=128,
                              fish_out_cap=1.5 if cap_on else 0.0, fish_out_cap_p=2.0,
                              fish_out_cap_ref="mid", fish_remat=remat, mix_ctx=True)
    consts, lt = bt.make_consts(cfg)
    params = model.init_params(jax.random.PRNGKey(9), cfg, lt)
    cdt = cfg.cdt
    rng = np.random.default_rng(79)
    partitioned, replicated = P(ms.AX), P()
    rows = mesh.devices.size * batch_per_core
    xy = rng.integers(4, cfg.V - 1, (rows, cfg.T + 1), dtype=np.int32)
    xy[0, 0] = bt.EOS
    xy[:, cfg.T // 2] = bt.EOS
    prep = hostprep.induct_parallel(xy[:, :-1], cfg.V, consts["lock_bucket"], threads=2)
    xy, prep = ms.put(xy, mesh, partitioned), ms.put(prep, mesh, partitioned)
    rest = ms.put({k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")}, mesh, replicated)
    fish = params["fish"]
    layers = [ms.put({k: v[m * 4:(m + 1) * 4] for k, v in fish.items()}, mesh, partitioned) for m in range(2)]
    routers = [ms.put(w.astype(cdt), mesh, replicated) for w in params["fish_moe_router"]]
    tau = ms.put(model.init_tau(cfg), mesh, replicated)
    capr = [ms.put(np.array([0.05], np.float32), mesh, replicated) for _ in layers]

    ref = ms2.MeshStep2(cfg, consts, mesh)
    fast_cfg = dataclasses.replace(cfg, fish_fast_bwd=True, fish_save_ye=save_ye, fish_local_norm=local_norm)
    fast = ms2.MeshStep2(fast_cfg, consts, mesh)
    assert ref.fish_first is None and ref.fish_bwd_first is None
    full_bwd, first_bwd = fast.fish_bwd, fast.fish_bwd_first
    calls = []

    def track_full(*args):
        calls.append("full")
        return full_bwd(*args)

    def track_first(*args):
        calls.append("first")
        return first_bwd(*args)

    fast.fish_bwd, fast.fish_bwd_first = track_full, track_first
    assert_same_bits(fast.trunk(rest, xy, prep, tau), ref.trunk(rest, xy, prep, tau))
    before = ref.forward_backward(rest, layers, routers, xy, prep, tau, split=True, capr=capr)
    after = fast.forward_backward(rest, layers, routers, xy, prep, tau, split=True, capr=capr)
    assert calls == ["full", "first"]
    for key in ("tvec", "rvec", "avs", "loads", "tau_new"):
        assert_same_bits(after[key], before[key])
    assert_same_bits(after["grads"]["mix_u"], before["grads"]["mix_u"])
    grads = [relative_error(a, b) for a, b in zip(jax.tree.leaves(after["grads"]), jax.tree.leaves(before["grads"]))]
    norms = [relative_error(a, b) for a, b in zip(after["gnorm"], before["gnorm"])]
    assert max(grads + norms) < (0.015 if dtype == "bf16" else 3e-5), (grads, norms)

    # Обидва варіанти VJP шару 0 мають повернути ті самі градієнти параметрів.
    h = ref.trunk_h(rest, xy, prep, tau)[0]
    fwd_args = layers[0], routers[0], h, xy, capr[0]
    full_fwd = fast.fish(*fwd_args)
    res = full_fwd[3]
    if cap_on:
        assert np.min(np.asarray(res[16])) < 1
    if save_ye:
        assert res[-1].dtype == jnp.float32 and res[-1].shape == res[0].shape
    dh = ms.put(rng.standard_normal(h.shape, dtype=np.float32).astype(h.dtype), mesh, partitioned)
    args = layers[0], routers[0], h, xy, dh, res
    gl, gr, dh0, gnorm = full_bwd(*args)
    assert dh0.dtype == cdt and np.any(np.asarray(dh0) != np.asarray(dh))
    if local_norm:
        first_fwd = fast.fish_first(*fwd_args)
        assert_same_bits(first_fwd[:3], full_fwd[:3])
        first_res = first_fwd[3]
        assert first_res[0].dtype == jnp.float32 and first_res[0].shape == res[0].shape
        assert len(first_res) == len(res) - 2
        loc_g, loc_w, loc_gn = first_bwd(*args[:-1], first_res)
        assert_same_bits((loc_g["up"], loc_g["down"], loc_w), (gl["up"], gl["down"], gr))
        # Розкладка пакетного матмулу і порядок підсумовування впливають на округлення, особливо біля нуля.
        f32_eps = np.finfo(np.float32).eps
        norm_tol = float(jnp.finfo(cdt).eps) / 2 if dtype == "bf16" else 4 * f32_eps
        assert relative_error(loc_g["norm"], gl["norm"]) <= norm_tol
        np.testing.assert_array_equal(np.asarray(loc_gn)[:, (0, 2)], np.asarray(gnorm)[:, (0, 2)])
        gn_new = np.asarray(loc_gn, np.float64)[:, 1]
        gn_ref = np.asarray(gnorm, np.float64)[:, 1]
        quantized_norm_delta = np.asarray(loc_g["norm"], np.float64) - np.asarray(gl["norm"], np.float64)
        assert np.all(np.abs(gn_new - gn_ref) <= np.linalg.norm(quantized_norm_delta, axis=1) + 4 * f32_eps * gn_ref)
    else:
        assert_same_bits(first_bwd(*args), (gl, gr, gnorm))
    print(f"{dtype} B={batch_per_core} W=2 M=2 cap={cap_on} remat={remat} save_ye={save_ye} local_norm={local_norm}; "
          f"rel grad {max(grads):.2e}, rel norm {max(norms):.2e}")

    if local_norm and dtype == "bf16" and cap_on and not remat:
        icfg = main5.icfg(dtype)
        reuse_cfg = dataclasses.replace(fast_cfg, fish_reuse_gnorm=True)
        step = ms2.make_train_step2(reuse_cfg, consts, mesh, icfg)
        shared = ms2.make_train_step2(reuse_cfg, consts, mesh, icfg, share=step)
        assert shared.block.fish_first is step.block.fish_first
        assert shared.block.fish_bwd_first is step.block.fish_bwd_first
        assert shared.block.fish_bwd_train_first is step.block.fish_bwd_train_first
        regular = dataclasses.replace(reuse_cfg, fish_local_norm=False)
        unshared = ms2.make_train_step2(regular, consts, mesh, icfg, share=step)
        assert unshared.block.fish_first is None and unshared.block.fish_bwd_first is not step.block.fish_bwd_first
        dedicated = ms2.make_train_step2(fast_cfg, consts, mesh, icfg, share=step)
        assert dedicated.block.fish_bwd_train is None and dedicated.block.fish_bwd_train_first is None
        fallback = ms2.make_train_step2(reuse_cfg, consts, mesh, dataclasses.replace(icfg, gearbox=False))
        assert fallback.opt.upd_fish_with_gnorm is None
        mix_u = step.block.zeros_mix_u()
        state = dict(rest=rest, layers=layers, routers=routers, tau=tau, capr=capr, mix_u=mix_u, step=0,
                     opt=step.init_opt(layers, routers, mix_u))
        batch = dict(xy=xy, prep=prep, lr=np.float32(1e-4), card=0)
        # RNK_FUSE (типово = RNK): prep_h/upd_fish/merge_fin_r — одна програма opt_fused замість opt_fish
        fused = ms2.PREP_HOST and os.environ.get("RNK_FUSE", os.environ.get("RNK", "0")) == "1"
        only = ("fish_fwd", "fish_fwd_full", "fish_bwd", "fish_bwd_full", "opt_fused" if fused else "opt_fish")
        times, _, errs = step.warmup(state, batch, parallel=False, only=only)
        assert not errs and times.keys() == set(only), errs
        state_reuse, metrics_reuse = step(state, batch)
        state_dedicated, metrics_dedicated = dedicated(state, batch)
        assert_same_bits(state_reuse, state_dedicated)
        gn_reuse, gn_dedicated = metrics_reuse["fb"]["gnorm"], metrics_dedicated["fb"]["gnorm"]
        norm_error = max(relative_error(a, b) for a, b in zip(gn_reuse, gn_dedicated))
        assert norm_error <= 4 * np.finfo(np.float32).eps
        print(f"Instinct gnorm reuse max rel {norm_error:.2e}; стан тренера побітово однаковий")


def test_multilayer():
    run_mesh("bf16", 1, cap_on=True, remat=True, save_ye=False)
    run_mesh("bf16", 2, cap_on=False, remat=False, save_ye=True, local_norm=True)
    run_mesh("f32", 1, cap_on=True, remat=True, save_ye=True, local_norm=True)
    run_mesh("bf16", 1, cap_on=True, remat=False, save_ye=True, local_norm=True)


if __name__ == "__main__":
    test_dot_types()
    test_multilayer()
    print("OK")
