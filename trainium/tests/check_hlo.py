"""(18.11: повний набір блоків тренера з прапорцями сесії — tests/check_hlo_all.py.)
Перевірка графів УСІХ блоків кроку на повних формах (без виконання і без ваг): neuronx-cc для trn2 не приймає
  • reduce з кількома операндами (NCC_ISPP027, сесія 10: Instinct _rms_gg), • sort (NCC_EVRF029, сесія 3),
  • conditional (динамічна гілка lax.cond), • custom-call (Pallas/TPU-ядра).
Кожен блок lower-иться на 64 віртуальних CPU-ядрах з тими самими формами й розкладкою, що на trn2, і перевіряється
його HLO (те, що отримує компілятор) і StableHLO. Запуск: PYTHONIOENCODING=utf-8 python tests/check_hlo.py [--B 1,2]"""
import os, sys, re, argparse
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=64"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2
from trn import opt_split as osp
from memarch_jax import model

ap = argparse.ArgumentParser()
ap.add_argument("--B", default="1,2")
ap.add_argument("--variants", default="s1,s1f,s1r,s1f_tail,s1f_tail_compact")
a = ap.parse_args()
W, E, M = 64, 128, 1
mesh = ms.make_mesh(jax.devices()[:W])
S, R = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
SD = jax.ShapeDtypeStruct
sd = lambda shape, dt, sh: SD(tuple(shape), jnp.dtype(dt), sharding=sh)
with_sh = lambda tree, sh: jax.tree_util.tree_map(lambda s: sd(s.shape, s.dtype, sh), tree)

RE_REDUCE = re.compile(r"=\s*\(([^)]*)\)\s*reduce\(")          # HLO: кортежний результат reduce = variadic
bad_total = 0


def check(name, lowered):
    global bad_total
    hlo = lowered.compiler_ir("hlo").as_hlo_text()
    shlo = lowered.as_text()
    var_red = []
    for ln in hlo.splitlines():
        if " reduce(" in ln or " reduce-window(" in ln:
            lhs = ln.split(" reduce")[0]
            if re.search(r"=\s*\(", lhs):
                var_red.append(ln.strip()[:160])
    n_sort = len(re.findall(r"\bsort\(", hlo))
    n_cond = len(re.findall(r"\bconditional\(", hlo))
    n_cc = len(re.findall(r"custom-call\(", hlo))
    cc_targets = sorted(set(re.findall(r'custom_call_target="([^"]+)"', hlo)))
    # службові маркери розбиття (shard_map/Shardy) — не обчислення; усе інше (Pallas, TPU-ядра, ApproxTopK…) — заборонено
    cc_bad = [t for t in cc_targets if t not in ("Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape")
              and not t.startswith("xla.sdy.")]
    n_red = hlo.count(" reduce(")
    ok = not var_red and n_sort == n_cond == 0 and not cc_bad
    bad_total += 0 if ok else 1
    print(f"{'OK ' if ok else 'BAD'} {name:29s} reduce {n_red:4d}, variadic {len(var_red)}, sort {n_sort}, cond {n_cond}, "
          f"custom-call {cc_targets or '-'}; HLO {len(hlo) // 1024} КБ, StableHLO {len(shlo) // 1024} КБ")
    for v in var_red[:5]:
        print("      variadic:", v)
    return ok


for B in [int(b) for b in a.B.split(",")]:
    vnames = a.variants.split(",")
    extra = dict(rope_read="v4", **main5.cfg_extra())
    cfgs = {v: bt.make_cfg("full", B, 0, M, E, 0, 2, 1.0, "bf16", "block", dict(extra, **bench2.VARIANTS[v])) for v in vnames}
    cfg = cfgs[vnames[0]]
    consts, lt = bt.make_consts(cfg)
    T, d, HF, N = cfg.T, cfg.d, cfg.fish_hf, W * B
    rest = with_sh(bt.trunk_shapes(cfg, lt), R)
    layer = {"down": sd((E, HF, d), jnp.bfloat16, S), "norm": sd((E, d), jnp.bfloat16, S), "up": sd((E, d, HF), jnp.bfloat16, S)}
    router = sd((d, E), jnp.bfloat16, R)
    tau = sd((2,), jnp.float32, R)
    xy = sd((N, T + 1), jnp.int32, S)
    prep = dict(cand=sd((N, T, 3), jnp.int32, S), on=sd((N, T, 3), jnp.bool_, S), bk=sd((N, T), jnp.int32, S),
                src=sd((N, T, 3), jnp.int32, S), rem=sd((N, T), jnp.int8, S), rem_y=sd((N, T), jnp.int32, S))
    icfg = main5.icfg("bf16")
    steps = {}
    for v in vnames:
        steps[v] = ms2.make_train_step2(cfgs[v], consts, mesh, icfg, rollback=True, share=steps[vnames[0]] if steps else None)
    print(f"=== B={B} (слів на ядро {B * T}), варіанти {vnames}")
    for i, v in enumerate(vnames):
        bl = steps[v].block
        tr = jax.eval_shape(bl.trunk, rest, xy, prep, tau)
        h, c1, g, rtn, tvec = (sd(tr[0].shape, tr[0].dtype, S), sd(tr[1].shape, tr[1].dtype, S), sd(tr[2].shape, tr[2].dtype, S),
                               sd(tr[3].shape, tr[3].dtype, R), sd(tr[4].shape, tr[4].dtype, S))
        check(f"B{B}.{v}.trunk", bl.trunk.lower(rest, xy, prep, tau))
        fo = jax.eval_shape(bl.fish, layer, router, h, xy, sd((1,), jnp.float32, R))
        res = tuple(sd(s.shape, s.dtype, S) for s in fo[3])
        av = sd(fo[1].shape, fo[1].dtype, S)
        ta = jax.eval_shape(bl.tail, rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R))
        check(f"B{B}.{v}.tail", bl.tail.lower(rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R)))
        if bl.tail_compact is not None:
            check(f"B{B}.{v}.compact", bl.tail_compact.lower(rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R)))
        if i:
            continue
        check(f"B{B}.fish_fwd", bl.fish.lower(layer, router, h, xy, sd((1,), jnp.float32, R)))
        dh = sd(ta[0].shape, ta[0].dtype, S)
        rvec = sd(ta[1].shape, ta[1].dtype, S)
        check(f"B{B}.fish_bwd", bl.fish_bwd.lower(layer, router, h, xy, dh, res))
        op = steps[v].opt
        small = with_sh({k: SD(np.asarray(x).shape, np.asarray(x).dtype) for k, x in op.so.init_small().items()}, R)
        sc = sd((2,), jnp.float32, R)
        check(f"B{B}.opt_prep", op.prep.lower(small, sc, tvec, rvec, av, [sd((1,), jnp.float32, R)]))
        mi = jax.eval_shape(op.init_fish, layer)
        mm, cs = with_sh(mi[0], S), with_sh(mi[1], S)
        check(f"B{B}.opt_init_fish", op.init_fish.lower(layer))
        i32 = sd((), jnp.int32, R)
        check(f"B{B}.opt_fish", op.upd_fish.lower(layer, layer, mm, cs, small, sc, i32))
        uf = jax.eval_shape(op.upd_fish, layer, layer, mm, cs, small, sc, i32)
        ri = jax.eval_shape(op.init_router, {"w": router})
        rm, rc = with_sh(ri[0], R), with_sh(ri[1], R)
        check(f"B{B}.opt_init_router", op.init_router.lower({"w": router}))
        check(f"B{B}.opt_router", op.upd_router.lower({"w": router}, {"w": router}, rm, rc, small, i32, i32, sc))
        ur = jax.eval_shape(op.upd_router, {"w": router}, {"w": router}, rm, rc, small, i32, i32, sc)
        check(f"B{B}.opt_merge_fin", op.merge_fin.lower(small, [with_sh(uf[3], S)], [with_sh(uf[4], S)],
                                                        [with_sh(ur[3], R)], [with_sh(ur[4], R)]))
        if B == 1:
            s9 = ms.MeshStep(cfgs[vnames[0]], consts, mesh)
            x = sd((N, T), jnp.int32, S)
            check("B1.diag.s9_trunk", s9.trunk.lower(rest, x, prep, tau))
print("ПІДСУМОК:", "усі блоки чисті" if bad_total == 0 else f"ПРОБЛЕМНИХ БЛОКІВ: {bad_total}")
sys.exit(1 if bad_total else 0)
