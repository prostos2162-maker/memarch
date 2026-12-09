"""HLO УСІХ блоків, які компілює тренер trn/train_trn.py (злиття 18.11), на повних формах, 64 віртуальні ядра:
trunk, trunk_h, side, tail, tail_fast, tail_compact, syn.tail, fish_fwd, fish_bwd, opt_prep, opt_fish, opt_merge_fin_r,
opt_init_fish/router/mixu, ev.trunk, ev.tail, fresh_fish — з прапорцями перевірочної сесії (fish_out_cap, mix_ctx,
B=2 з row_loop, fish_no_remat, fish_fast_cumsum). Заборонено на trn2: reduce з кількома операндами (NCC_ISPP027),
sort (NCC_EVRF029), conditional, custom-call (крім маркерів розбиття).
--mem: ще пікова пам'ять кожного блока: модель neuronx-cc (tests/hlo_mem.py: io + 1.55·жива множина + копії
dynamic-update-slice на кожну ітерацію циклів; відкалібровано на opt_fish check2 48.79 ГБ і s1.tail B=2 26.62 ГБ) і, для
порівняння, XLA CPU (compile().memory_analysis() — оновлює DUS на місці, тому для циклів занижує в рази).
Блок понад 20 ГБ (24 ГБ мінус запас) — BAD.
Запуск: PYTHONIOENCODING=utf-8 python tests/check_hlo_all.py --B 1,2 --variants t1f_tail_compact,t1f [--mem]"""
import os, sys, re, argparse, dataclasses, time
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=64"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from trn import bench_trn as bt, meshstep as ms, meshstep2 as ms2, main5, bench2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlo_mem

ap = argparse.ArgumentParser()
ap.add_argument("--B", default="1,2")
ap.add_argument("--variants", default="t1f_tail_compact,t1f")
ap.add_argument("--cap", type=float, default=1.5)
ap.add_argument("--mix_ctx", type=int, default=1)
ap.add_argument("--b2_flags", type=int, default=1, help="B>1: --fish_no_remat --fish_fast_cumsum (як у сесії)")
ap.add_argument("--fish_fast_bwd", action="store_true")
ap.add_argument("--fish_no_remat", action="store_true")
ap.add_argument("--fish_save_ye", action="store_true")
ap.add_argument("--fish_local_norm", action="store_true")
ap.add_argument("--fish_reuse_gnorm", action="store_true")
ap.add_argument("--mem", action="store_true")
ap.add_argument("--only", default="", help="лише блоки з цими підрядками (через кому)")
a = ap.parse_args()
W, E, M = 64, 128, 1
mesh = ms.make_mesh(jax.devices()[:W])
S, R = NamedSharding(mesh, P("x")), NamedSharding(mesh, P())
SD = jax.ShapeDtypeStruct
sd = lambda shape, dt, sh: SD(tuple(shape), jnp.dtype(dt), sharding=sh)
with_sh = lambda tree, sh: jax.tree_util.tree_map(lambda s: sd(s.shape, s.dtype, sh), tree)
bad_total = 0
GB = 1024 ** 3
mem_rows = []


def check(name, fn, *args):
    global bad_total
    if a.only and not any(o in name for o in a.only.split(",")):
        return True
    t0 = time.perf_counter()
    lowered = fn.lower(*args)
    hlo = lowered.compiler_ir("hlo").as_hlo_text()
    var_red = [ln.strip()[:160] for ln in hlo.splitlines()
               if (" reduce(" in ln or " reduce-window(" in ln) and re.search(r"=\s*\(", ln.split(" reduce")[0])]
    n_sort = len(re.findall(r"\bsort\(", hlo))
    n_cond = len(re.findall(r"\bconditional\(", hlo))
    cc = sorted(set(t for t in re.findall(r'custom_call_target="([^"]+)"', hlo)
                    if not t.startswith("xla.sdy.") and t not in ("Sharding", "SPMDFullToShardShape", "SPMDShardToFullShape")))
    ok = not var_red and n_sort == n_cond == 0 and not cc
    bad_total += 0 if ok else 1
    mem = ""
    if a.mem:
        e = hlo_mem.estimate(lowered)
        cpu = ""
        try:
            ma = lowered.compile().memory_analysis()
            tot = (ma.argument_size_in_bytes + ma.output_size_in_bytes + ma.temp_size_in_bytes - ma.alias_size_in_bytes)
            cpu = f", XLA CPU {tot / GB:.2f}"
        except Exception as ex:  # noqa: BLE001
            cpu = f", XLA CPU: {type(ex).__name__}"
        mem = (f"; оцінка neuron {e['neuron']:6.2f} ГБ (io {e['io']:.2f}, жива {e['seq']:.2f}, DUS у циклах {e['dus']:.2f}"
               f"{cpu})")
        mem_rows.append((name, e["neuron"]))
        if e["neuron"] > hlo_mem.LIMIT:
            ok = False
            bad_total += 1
    print(f"{'OK ' if ok else 'BAD'} {name:34s} variadic {len(var_red)}, sort {n_sort}, conditional {n_cond}, "
          f"custom-call {cc or '-'}; HLO {len(hlo) // 1024} КБ{mem} ({time.perf_counter() - t0:.0f} с)", flush=True)
    for v in var_red[:3]:
        print("      variadic:", v)
    return ok


for B in [int(b) for b in a.B.split(",")]:
    vnames = a.variants.split(",")
    eos = 131072
    icfg = dataclasses.replace(main5.icfg("bf16"), lr_mul=(("fish.", 0.25), ("final.", 0.25)),
                               gear_cap=(("fish.up", 0.25), ("fish.norm", 0.25)))
    cfgs = {}
    for v in vnames:
        extra = dict(dict(rope_read="v4", **main5.cfg_extra()), **bench2.VARIANTS[v], rope_doc_eos=eos,
                     fish_out_cap=a.cap, fish_out_cap_p=2.0, fish_out_cap_ref="mid", mix_ctx=bool(a.mix_ctx),
                     row_loop=B > 1)
        if B > 1 and a.b2_flags:
            extra.update(fish_remat=False, fish_fast_cumsum=True)
        if a.fish_no_remat:
            extra["fish_remat"] = False
        if a.fish_fast_bwd:
            extra["fish_fast_bwd"] = True
        if a.fish_save_ye:
            extra["fish_save_ye"] = True
        if a.fish_local_norm:
            extra["fish_local_norm"] = True
        if a.fish_reuse_gnorm:
            extra["fish_reuse_gnorm"] = True
        cfgs[v] = bt.make_cfg("full", B, 0, M, E, 0, 2, 1.0, "bf16", "block", extra)
    cfg = cfgs[vnames[0]]
    consts, lt = bt.make_consts(cfg)
    T, d, HF, N = cfg.T, cfg.d, cfg.fish_hf, W * B
    rest = with_sh(bt.trunk_shapes(cfg, lt), R)
    layer = {"down": sd((E, HF, d), jnp.bfloat16, S), "norm": sd((E, d), jnp.bfloat16, S), "up": sd((E, d, HF), jnp.bfloat16, S)}
    router = sd((d, E), jnp.bfloat16, R)
    tau = sd((2,), jnp.float32, R)
    xy = sd((N, T + 1), jnp.int32, S)
    prep = dict(cand=sd((N, T, 3), jnp.int32, S), on=sd((N, T, 3), jnp.bool_, S), bk=sd((N, T), jnp.int32, S),
                src=sd((N, T, 3), jnp.int32, S), rem=sd((N, T), jnp.int8, S), rem_y=sd((N, T), jnp.int32, S),
                kind=sd((N, 1), jnp.int32, S), fish=sd((N, 2), jnp.int32, S))
    eprep = {k: v for k, v in prep.items() if k not in ("kind", "fish")}
    eprep["first128"] = sd((N, T), jnp.int8, S)
    capr = [sd((1,), jnp.float32, R)]
    mix_u = sd((d,), jnp.bfloat16, R)
    print(f"=== B={B} (слів на ядро {B * T}), варіанти {vnames}, межа фішок {a.cap}, mix_ctx {a.mix_ctx}, "
          f"row_loop {cfg.row_loop}, fish_remat {cfg.fish_remat}, fast_cumsum {cfg.fish_fast_cumsum}", flush=True)
    for iv, v in enumerate(vnames):
        st = ms2.make_train_step2(cfgs[v], consts, mesh, icfg, rollback=False)
        cfg_syn = dataclasses.replace(cfgs[v], remind_only=True, remind_w=1.0, remind_mean=True, remind_strict=False)
        sy = ms2.make_train_step2(cfg_syn, consts, mesh, icfg, share=st, share_trunk=True, rb=st.rb)
        bl = st.block
        tr = jax.eval_shape(bl.trunk, rest, xy, prep, tau)
        sy.block.keys["trunk"] = bl.keys["trunk"]
        h = sd(tr[0].shape, tr[0].dtype, S)
        c1, g, rtn, tvec = (sd(tr[1].shape, tr[1].dtype, S), sd(tr[2].shape, tr[2].dtype, S), sd(tr[3].shape, tr[3].dtype, R),
                            sd(tr[4].shape, tr[4].dtype, S))
        pre = f"B{B}.{v}."
        check(pre + "trunk", bl.trunk, rest, xy, prep, tau)
        check(pre + "trunk_h", bl.trunk_h, rest, xy, prep, tau)
        check(pre + "side", bl.side, rest, h, xy, prep)
        ta = jax.eval_shape(bl.tail, rest, h, c1, g, tau, rtn, xy, prep, mix_u)
        check(pre + "tail", bl.tail, rest, h, c1, g, tau, rtn, xy, prep, mix_u)
        check(pre + "tail_fast", bl.tail_fast, rest, h, c1, g, tau, rtn, xy, prep, mix_u)
        if bl.tail_compact is not None:
            check(pre + "tail_compact", bl.tail_compact, rest, h, c1, g, tau, rtn, xy, prep, mix_u)
        check(pre + "syn.tail", sy.block.tail, rest, h, c1, g, tau, rtn, xy, prep, mix_u)
        check(pre + "ev.trunk", bl._ev_trunk, rest, xy, eprep, tau)
        ev = jax.eval_shape(bl._ev_trunk, rest, xy, eprep, tau)
        check(pre + "ev.tail", bl._ev_tail, rest, h, sd(ev[1].shape, ev[1].dtype, S), sd(ev[2].shape, ev[2].dtype, S),
              tau, xy, eprep, mix_u)
        if iv:
            continue
        fwd = bl.fish_first if bl.fish_first is not None else bl.fish
        check(f"B{B}.fish_fwd", fwd, layer, router, h, xy, capr[0])
        if bl.fish_first is not None:
            check(f"B{B}.fish_fwd_full", bl.fish, layer, router, h, xy, capr[0])
        fo = jax.eval_shape(fwd, layer, router, h, xy, capr[0])
        res = tuple(sd(s.shape, s.dtype, S) for s in fo[3])
        full_bwd, first_bwd = bl.backward_programs(a.fish_reuse_gnorm)
        bwd = first_bwd if first_bwd is not None else full_bwd
        check(f"B{B}.fish_bwd", bwd, layer, router, h, xy, h, res)
        op = st.opt
        small = with_sh({k: SD(np.asarray(x).shape, np.asarray(x).dtype) for k, x in op.so.init_small().items()}, R)
        sc = sd((2,), jnp.float32, R)
        av = sd(fo[1].shape, fo[1].dtype, S)
        check(f"B{B}.opt_prep", op.prep, small, sc, tvec, sd(ta[1].shape, ta[1].dtype, S), av, capr)
        mi = jax.eval_shape(op.init_fish, layer)
        mm, cs = with_sh(mi[0], S), with_sh(mi[1], S)
        check(f"B{B}.opt_init_fish", op.init_fish, layer)
        i32 = sd((), jnp.int32, R)
        update = op.upd_fish_with_gnorm if a.fish_reuse_gnorm else op.upd_fish
        check(f"B{B}.opt_fish", update, layer, layer, mm, cs, small, sc, i32)
        uf = jax.eval_shape(update, layer, layer, mm, cs, small, sc, i32)
        ri = jax.eval_shape(op.init_router, {"w": router})
        rm, rc = with_sh(ri[0], R), with_sh(ri[1], R)
        check(f"B{B}.opt_init_router", op.init_router, {"w": router})
        ux = ()
        if op.mix_on:
            check(f"B{B}.opt_init_mixu", op.init_mixu, {"w": mix_u})
            ui = jax.eval_shape(op.init_mixu, {"w": mix_u})
            ux = (mix_u, sd((d,), jnp.float32, R), with_sh(ui[0], R), with_sh(ui[1], R))
        check(f"B{B}.opt_merge_fin_r", op.merge_fin_r, small, [with_sh(uf[3], S)], [with_sh(uf[4], S)], [router], [router],
              [rm], [rc], sc, ux)
print("ПІДСУМОК:", "усі блоки чисті" if bad_total == 0 else f"ПРОБЛЕМНИХ БЛОКІВ: {bad_total}")
if mem_rows:
    print("НАЙБІЛЬШІ ЗА ПАМ'ЯТТЮ:", ", ".join(f"{n} {g_:.2f} ГБ" for n, g_ in sorted(mem_rows, key=lambda r: -r[1])[:8]))
sys.exit(1 if bad_total else 0)
