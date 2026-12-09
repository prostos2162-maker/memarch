"""Перепис операцій StableHLO кожного блока кроку (безкоштовно, на ПК): які операції піде компілювати neuronx-cc.
Відомо з сесії 3: sort на trn2 НЕ підтримується (NCC_EVRF029). Підозрілі: sort, while, scatter, rng*, case,
reduce_window, dynamic_*. Запуск: python -m trn.op_census [small|full] [--train_trunk]"""
import collections, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from memarch_jax import config, model, instinct, induct
from trn import blockstep as bs, step_trn

SUS = ("sort", "while", "scatter", "rng", "case", "reduce_window", "dynamic", "select_and_scatter", "custom_call", "triangular", "cholesky", "fft")


def specs_of(tree):
    return jax.tree_util.tree_map(lambda a: jax.ShapeDtypeStruct(np.shape(a), a.dtype), tree)


def census(name, fn, *args):
    txt = jax.jit(fn).lower(*args).as_text()
    ops = collections.Counter(re.findall(r"stablehlo\.([a-z_]+)", txt))
    sus = {k: v for k, v in ops.items() if any(s in k for s in SUS)}
    print(f"{name:10s} операцій {sum(ops.values()):6d}  видів {len(ops):3d}  підозрілі: {sus or '—'}")
    return ops


def build(size="small", frozen=True, M=1, E=4):
    from trn import bench_trn as bt
    cfg = bt.make_cfg(size, 1, 0, M, E)
    consts, lt = bt.make_consts(cfg)
    rest = bt.trunk_shapes(cfg, lt)
    xy, x, prep, tau = bt.batch_specs(cfg, 1)
    S = jax.ShapeDtypeStruct
    dt = cfg.cdt
    fish = {"down": S((cfg.fish_hf, cfg.d), dt), "norm": S((cfg.d,), dt), "up": S((cfg.d, cfg.fish_hf), dt)}
    w = S((cfg.d, E), dt)
    return cfg, consts, rest, fish, w, xy, x, prep, tau


def blocks(cfg, consts, rest, fish, w, xy, x, prep, tau, frozen=True):
    """→ список (ім'я, функція, аргументи-форми) усіх блоків кроку (малі блоки: одна фішка, роутер, збирання)."""
    from trn import fishsplit as fsp, opt_split as osp
    st = bs.BlockStep(cfg, consts, frozen_trunk=frozen, jit=lambda f: f)
    S = jax.ShapeDtypeStruct
    E = w.shape[-1]
    ts, sit = jax.eval_shape(st.trunk_fwd, rest, x, prep, tau)
    h = ts["h"]
    aux = S((), jnp.float32)
    xgs, gws, toks, _, _ = jax.eval_shape(st.route, w, h, x)
    out = [("trunk", st.trunk_fwd, (rest, x, prep, tau)), ("route", st.route, (w, h, x)),
           ("fish_apply", st.fish_apply, (fish, xgs[0], gws[0])), ("combine", st.combine, (h, toks, xgs)),
           ("tail", st.tail, (rest, h, (aux,), ts, xy, prep)), ("combine_bwd", st.combine_bwd, (h, toks)),
           ("fish_bwd", st.fish_bwd, (fish, xgs[0], gws[0], xgs[0])), ("route_bwd", st.route_bwd, (w, h, x, xgs, gws, aux))]
    if not frozen:
        out.append(("trunk_bwd", st.trunk_bwd, (rest, x, prep, tau, h, ts["lh"], ts["g"])))
    icfg = instinct.InstinctCfg(lr_peak=1e-4, use_pallas=False, sr=cfg.dtype == "bf16", rel_cond=False)
    so = osp.SplitOpt(fish, w, E, 1, cfg.d, icfg, jit=lambda f: f)
    small = jax.tree_util.tree_map(lambda a_: S(a_.shape, a_.dtype), so.init_small())
    m_f, cs_f = jax.eval_shape(so.init_fish, fish)
    i32, f32 = S((), jnp.int32), S((), jnp.float32)
    out.append(("opt_prep", so.prep, (small, f32, sit, f32)))
    out.append(("opt_fish", so.fish, (fish, fish, m_f, cs_f, small, i32, i32, f32)))
    out.append(("opt_fin", so.fin, (small,)))
    return out


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "small"
    frozen = "--train_trunk" not in sys.argv
    b = build(size)
    tot = collections.Counter()
    for name, fn, args in blocks(*b, frozen=frozen):
        tot += census(name, fn, *args)
    print("усі види:", dict(sorted(tot.items(), key=lambda kv: -kv[1])))
