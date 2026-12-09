"""CPU-паритет хвоста й градієнтів фішок у MeshStep2 (дві репліки, два final-блоки)."""
import dataclasses
import os
import sys

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=2"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from memarch_jax import light, model
from trn import bench_trn as bt, hostprep, main5, meshstep as ms, meshstep2 as ms2
from trn.bench2 import VARIANTS


def test_qkv():
    """Окремі котангенси Q/K/V перевіряють точки bf16-округлення і порядок додавання."""
    rng = np.random.default_rng(17)
    for dtype in (jnp.float32, jnp.bfloat16):
        x = jnp.asarray(rng.standard_normal((2, 63, 64), dtype=np.float32), dtype)
        w = jnp.asarray(rng.standard_normal((192, 64), dtype=np.float32), dtype)
        gs = tuple(jnp.asarray(rng.standard_normal(x.shape, dtype=np.float32), dtype) for _ in range(3))

        def value_and_pullback(project):
            def run(x, w, gs):
                out, pullback = jax.vjp(project, x, w)
                return out, pullback(gs)

            return jax.jit(run)(x, w, gs)

        ref = value_and_pullback(light._qkv_split)
        got = value_and_pullback(light._qkv_packed)
        for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
            np.testing.assert_array_equal(a, b)
        print(f"QKV {dtype.__name__}: виходи, dx і dW побітово однакові")


def relative(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return np.max(np.abs(a - b)) / max(1e-30, np.max(np.abs(b)))


def test_tail(dtype, batch_per_core):
    mesh = ms.make_mesh(jax.devices()[:2])
    num_fish = 4
    root = bt.make_cfg("small", batch_per_core, E=num_fish, dtype=dtype,
                       extra=dict(rope_read="v4", **VARIANTS["s1f"], **main5.cfg_extra()))
    cfg = dataclasses.replace(root, final=2, remind_q=4)
    fast = dataclasses.replace(cfg, **VARIANTS["s1f_tail"])
    consts, lt = bt.make_consts(cfg)
    params = model.init_params(jax.random.PRNGKey(18), cfg, lt)
    put_s = lambda x: ms.put(x, mesh, P(ms.AX))
    put_r = lambda x: ms.put(x, mesh, P())
    rest = put_r({k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")})
    layers = [put_s({k: params["fish"][k] for k in ms.FKEYS})]
    routers = [put_r(params["fish_moe_router"][0])]
    tau = put_r(model.init_tau(cfg))
    rng = np.random.default_rng(22 + batch_per_core)
    xy = rng.integers(4, cfg.V - 1, (mesh.devices.size * batch_per_core, cfg.T + 1), dtype=np.int32)
    xy[:, 0] = bt.EOS
    xy[:, cfg.T // 2] = bt.EOS
    xy, rem, rem_y = hostprep.needles(xy, rng, p=1.0, n=cfg.remind_q, tok0=cfg.remind_tok0, dist=48)
    assert np.count_nonzero(rem) > 0
    prep = hostprep.induct_parallel(xy[:, :-1], cfg.V, consts["lock_bucket"], threads=2)
    xy, prep = put_s(xy), put_s(dict(prep, rem=rem, rem_y=rem_y))

    ref, got = ms2.MeshStep2(cfg, consts, mesh), ms2.MeshStep2(fast, consts, mesh)
    # Один і той самий реальний вхід з точного троса й фішок для обох хвостів.
    trunk = ref.trunk(rest, xy, prep, tau)
    for a, b in zip(got.trunk(rest, xy, prep, tau), trunk):
        np.testing.assert_array_equal(a, b)
    h, c1, g, rtn, tvec = trunk
    cp0, mu0 = ref.zeros_capr(), ref.zeros_mix_u()
    h2, av, ld, res = ref.fish(layers[0], routers[0], h, xy, cp0[0])
    args = (rest, h2, c1, g, tau, rtn, xy, prep, mu0)
    dh0, vec0, tau0, _ = ref.tail(*args)
    dh1, vec1, tau1, _ = got.tail(*args)
    bwd0 = ref.fish_bwd(layers[0], routers[0], h, xy, dh0, res)
    bwd1 = ref.fish_bwd(layers[0], routers[0], h, xy, dh1, res)
    loss0, terms0, stats0, _ = ref.unpack_logs(tvec, vec0, [av], [ld])
    loss1, terms1, stats1, _ = got.unpack_logs(tvec, vec1, [av], [ld])
    eval0, eval1 = (step._ev_tail(rest, h2, c1, g, tau, xy, prep, mu0)[0] for step in (ref, got))   # [main, перші128 сума, к-сть]

    assert terms0.keys() == terms1.keys() and stats0.keys() == stats1.keys()
    assert terms0["remind"] > 0 and "iw" in terms0
    np.testing.assert_array_equal(tau0, tau1)
    grads = [relative(a, b) for a, b in zip(jax.tree.leaves(bwd1), jax.tree.leaves(bwd0))]
    e_loss = max(abs(loss1 - loss0), float(jnp.abs(eval1 - eval0)),
                 max(abs(terms1[k] - terms0[k]) for k in terms0))
    e_stats = max(abs(stats1[k] - stats0[k]) for k in stats0)
    e_dh, e_grad = relative(dh1, dh0), max(grads)
    print(f"{dtype} B={batch_per_core} W=2: Δloss {e_loss:.2e}, Δstats {e_stats:.2e}, "
          f"rel dh {e_dh:.2e}, rel fish/router {e_grad:.2e}")
    assert e_loss < 2e-5 and e_stats < 2e-5
    assert max(e_dh, e_grad) < (3e-2 if dtype == "bf16" else 3e-5)


def test_compact_batch():
    """Місткість перевіряється окремо на кожному шарді після підміни цілей нагадувань."""
    mesh = ms.make_mesh(jax.devices()[:2])
    cfg = bt.make_cfg("small", B=8, E=4, extra=dict(rope_read="v4", **VARIANTS["s1f_tail_compact"], **main5.cfg_extra()))
    cfg = dataclasses.replace(cfg, d=64, head_dim=32, final=2, rare_cap=0.95)
    consts, lt = bt.make_consts(cfg)
    params = model.init_params(jax.random.PRNGKey(25), cfg, lt)
    put_s = lambda x: ms.put(x, mesh, P(ms.AX))
    put_r = lambda x: ms.put(x, mesh, P())
    rest = put_r({k: v for k, v in params.items() if k not in ("fish", "fish_moe_router")})
    sc = consts["sc"]
    common, rare = sc["sv_ids"][0], np.flatnonzero(sc["sv_pos"] == sc["K"])[0]
    rows = mesh.devices.size * cfg.B
    targets = np.full((rows, cfg.T), common, np.int32)
    targets.reshape(-1)[:ms2.TAIL_CE_COMPACT_ROWS - 1] = rare
    xy = np.pad(targets, ((0, 0), (1, 0)), constant_values=bt.EOS)
    marks = np.zeros(targets.shape, np.int8)
    rem_y = np.full_like(targets, rare)
    marks[cfg.B - 1, -1] = 1
    prep = dict(rem=marks, rem_y=rem_y)
    step = ms2.MeshStep2(cfg, consts, mesh)
    compact = ms2.compact_tail_ce_eligible(xy, prep, cfg, consts)
    assert compact and step.tail_program(compact) is step.tail_compact

    h = jax.random.normal(jax.random.PRNGKey(26), (rows, cfg.T, cfg.d)).astype(cfg.cdt)
    tau = model.init_tau(cfg)
    args = (rest, put_s(h), put_s(np.zeros_like(targets)), put_s(np.zeros(targets.shape, np.float32)),
            put_r(tau), put_r(tau[1]), put_s(xy), put_s(prep), step.zeros_mix_u())
    for a, b in zip(step.tail_program(compact)(*args), step.tail(*args)):
        np.testing.assert_array_equal(a, b)

    marks[cfg.B - 1, -2] = 1
    compact = ms2.compact_tail_ce_eligible(xy, prep, cfg, consts)
    assert not compact and step.tail_program(compact) is step.tail
    print("Компактна CE: loss, dh і tau збігаються побітово; надлишок на одному шарді вмикає повну програму")


if __name__ == "__main__":
    test_qkv()
    test_tail("f32", 1)
    test_tail("bf16", 1)
    test_tail("bf16", 2)
    test_compact_batch()
