"""(Застаріле 18.11: повний набір блоків тренера з прапорцями сесії — tests/check_hlo_all.py.)
 нових блоків тренера (trn/train_trn.py): trunk_h, side, tail_fast, хвіст синтетики, eval-стовбур і eval-хвіст
(з маскою first128) — на повних формах, 64 віртуальні ядра. Заборонено на trn2: reduce з кількома операндами, sort,
custom-call (крім маркерів розбиття). Запуск: PYTHONIOENCODING=utf-8 python tests/check_hlo_train.py"""
import os, sys, re, dataclasses
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=64"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2

W, E = 64, 128
mesh = ms.make_mesh(jax.devices()[:W])
S, R = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
SD = jax.ShapeDtypeStruct
sd = lambda shape, dt, sh: SD(tuple(shape), jnp.dtype(dt), sharding=sh)
with_sh = lambda tree, sh: jax.tree_util.tree_map(lambda s: sd(s.shape, s.dtype, sh), tree)
bad = 0


def check(name, lowered):
    global bad
    hlo = lowered.compiler_ir("hlo").as_hlo_text()
    var = [ln.strip()[:150] for ln in hlo.splitlines() if (" reduce(" in ln or " reduce-window(" in ln)
           and re.search(r"=\s*\(", ln.split(" reduce")[0])]
    srt = len(re.findall(r"\bsort\(", hlo))
    cnd = len(re.findall(r"conditional\(", hlo))
    cc = sorted(set(t for t in re.findall(r'custom_call_target="([^"]+)"', hlo)
                    if not t.startswith("xla.sdy.") and t not in ("Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape")))
    ok = not var and srt == 0 and not cc and cnd == 0
    bad += 0 if ok else 1
    print(f"{'OK ' if ok else 'BAD'} {name:22s} variadic {len(var)}, sort {srt}, conditional {cnd}, custom-call {cc or '-'}")
    for v in var[:3]:
        print("     ", v)


VAR = sys.argv[1] if len(sys.argv) > 1 else "s1f_tail_compact"
print("варіант", VAR, bench2.VARIANTS[VAR])
extra = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS[VAR], rope_doc_eos=131072)
cfg = bt.make_cfg("full", 1, 0, 1, E, 0, 2, 1.0, "bf16", "block", extra)
cfg_syn = dataclasses.replace(cfg, remind_only=True, remind_w=1.0, remind_mean=True, remind_strict=False)
consts, lt = bt.make_consts(cfg)
T, d, N = cfg.T, cfg.d, W
rest = with_sh(bt.trunk_shapes(cfg, lt), R)
tau = sd((2,), jnp.float32, R)
xy = sd((N, T + 1), jnp.int32, S)
prep = dict(cand=sd((N, T, 3), jnp.int32, S), on=sd((N, T, 3), jnp.bool_, S), bk=sd((N, T), jnp.int32, S),
            src=sd((N, T, 3), jnp.int32, S), rem=sd((N, T), jnp.int8, S), rem_y=sd((N, T), jnp.int32, S),
            kind=sd((N, 1), jnp.int32, S), fish=sd((N, 2), jnp.int32, S))
eprep = dict(cand=prep["cand"], on=prep["on"], bk=prep["bk"], src=prep["src"], rem=prep["rem"], rem_y=prep["rem_y"],
             first128=sd((N, T), jnp.int8, S))
icfg = main5.icfg("bf16")
st = ms2.make_train_step2(cfg, consts, mesh, icfg, rollback=True)
sy = ms2.make_train_step2(cfg_syn, consts, mesh, icfg, share=st, share_trunk=True, rb=st.rb)
bl = st.block
tr = jax.eval_shape(bl.trunk, rest, xy, prep, tau)
sy.block.keys["trunk"] = bl.keys["trunk"]
h = sd(tr[0].shape, tr[0].dtype, S)
c1, g, rtn = sd(tr[1].shape, tr[1].dtype, S), sd(tr[2].shape, tr[2].dtype, S), sd(tr[3].shape, tr[3].dtype, R)
jax.eval_shape(bl.tail, rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R))
check("trunk_h", bl.trunk_h.lower(rest, xy, prep, tau))
check("side", bl.side.lower(rest, h, xy, prep))
check("tail_fast", bl.tail_fast.lower(rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R)))
check("syn.tail", sy.block.tail.lower(rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R)))
check("tail", bl.tail.lower(rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R)))
if bl.tail_compact is not None:
    check("tail_compact", bl.tail_compact.lower(rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R)))
else:
    print("     tail_compact: немає (прапорець вимкнено або місткість ≤ компактної)")
check("trunk", bl.trunk.lower(rest, xy, prep, tau))
layer = {"down": sd((E, cfg.fish_hf, d), jnp.bfloat16, S), "norm": sd((E, d), jnp.bfloat16, S), "up": sd((E, d, cfg.fish_hf), jnp.bfloat16, S)}
router = sd((d, E), jnp.bfloat16, R)
check("fish_fwd", bl.fish.lower(layer, router, h, xy, sd((1,), jnp.float32, R)))
fo = jax.eval_shape(bl.fish, layer, router, h, xy, sd((1,), jnp.float32, R))
res = tuple(sd(x.shape, x.dtype, S) for x in fo[3])
check("fish_bwd", bl.fish_bwd.lower(layer, router, h, xy, h, res))
op = st.opt
small = with_sh({k: SD(np.asarray(x).shape, np.asarray(x).dtype) for k, x in op.so.init_small().items()}, R)
sc = sd((2,), jnp.float32, R)
mi = jax.eval_shape(op.init_fish, layer)
mm, cs = with_sh(mi[0], S), with_sh(mi[1], S)
i32 = sd((), jnp.int32, R)
check("opt_fish", op.upd_fish.lower(layer, layer, mm, cs, small, sc, i32))
uf = jax.eval_shape(op.upd_fish, layer, layer, mm, cs, small, sc, i32)
ri = jax.eval_shape(op.init_router, {"w": router})
rm, rc = with_sh(ri[0], R), with_sh(ri[1], R)
check("opt_merge_fin_r", op.merge_fin_r.lower(small, [with_sh(uf[3], S)], [with_sh(uf[4], S)], [router], [router], [rm], [rc], sc, ()))
tv = sd(tr[4].shape, tr[4].dtype, S)
ta = jax.eval_shape(bl.tail, rest, h, c1, g, tau, rtn, xy, prep, sd((cfg.d,), jnp.bfloat16, R))
check("opt_prep", op.prep.lower(small, sc, tv, sd(ta[1].shape, ta[1].dtype, S), sd(fo[1].shape, fo[1].dtype, S), [sd((1,), jnp.float32, R)]))
check("ev.trunk", bl._ev_trunk.lower(rest, xy, eprep, tau))
ev = jax.eval_shape(bl._ev_trunk, rest, xy, eprep, tau)
check("ev.tail", bl._ev_tail.lower(rest, h, sd(ev[1].shape, ev[1].dtype, S), sd(ev[2].shape, ev[2].dtype, S), tau, xy, eprep, sd((cfg.d,), jnp.bfloat16, R)))
print("ПІДСУМОК:", "усі блоки чисті" if bad == 0 else f"ПРОБЛЕМНИХ: {bad}")
