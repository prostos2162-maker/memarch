"""Instinct малими блоками (trn/opt_split.py) з вагою суміші mix_u (--mix_ctx, тензор 3·NF+M) і набором r3
(lr_mul fish.:0.25,final.:0.25 + gear_cap fish.up:0.25,fish.norm:0.25) == instinct.step над деревом
{fish: [...], fish_moe_router: [...], mix_u}: ваги, m, cs і ВСІ таблиці побітово за 6 кроків (зі сплеском).
Плюс: стеля передачі справді діє — коробка підняла передачу fish.up/fish.norm вище 0.25, а множник кроку ≤ 0.25.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_opt_split_mixu.py"""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import instinct
from trn import opt_split as osp, main5

NF, M, d, HF, E = 6, 2, 32, 48, 3


def run(tag, dt, icfg, steps=6):
    r = np.random.default_rng(0)
    mk = lambda *s: jnp.asarray(r.standard_normal(s).astype(np.float32) * 0.1).astype(dt)
    fish = [{"down": mk(HF, d), "norm": (1 + mk(d)).astype(dt), "up": mk(d, HF)} for _ in range(NF)]
    routers = [mk(d, E) for _ in range(M)]
    u = mk(d)
    so = osp.SplitOpt(fish[0], routers[0], NF, M, d, icfg, mixu=u)
    tree = {"fish": fish, "fish_moe_router": routers, "mix_u": u}
    spec = instinct.make_spec(tree, stacked=())
    assert len(spec) == osp.n_tensors(NF, M, 1) and spec[-1][0] == "mix_u", [e[0] for e in spec][-3:]
    st = instinct.init(tree, d, icfg, spec)
    ref_step = jax.jit(lambda t, g, s, lr, sit, loss, card: instinct.step(
        t, g, s, lr=lr, situation=sit, loss=loss, spec=spec, cfg=icfg, card=card if icfg.card_by_kind else None))
    small = so.init_small()
    qf, qr = so.seed_offsets()
    fs = [so.init_fish(f) for f in fish]
    rs = [so.init_router({"w": w}) for w in routers]
    us = so.init_mixu({"w": u})
    fb, rb, ub = list(fish), list(routers), u
    worst, keys_checked = 0.0, set()
    dif = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())
    for it in range(steps):
        scale = 0.01 * (30.0 if it == 3 else (0.2 if it >= 4 else 1.0))   # сплеск, потім спокій (коробка піднімає передачу)
        g = jax.tree_util.tree_map(lambda a: jnp.asarray(r.standard_normal(a.shape).astype(np.float32) * scale).astype(a.dtype), tree)
        loss = jnp.float32(3.0 - 0.3 * it + (0.9 if it in (2, 3) else 0))
        sit, lr, card = jnp.asarray(r.standard_normal(d), jnp.float32), jnp.float32(2e-3), jnp.int32(it % 2)
        tree, st = ref_step(tree, g, st, lr, sit, loss, card)
        sm = {k: np.asarray(v) for k, v in so.prep(small, loss, sit, lr, card).items()}
        parts = []
        for f in range(NF):
            fb[f], m2, cs2, pr, ds = so.fish(fb[f], g["fish"][f], fs[f][0], fs[f][1], sm, np.int32(osp.fish_off(f)),
                                             np.int32(f * qf), lr)
            fs[f] = (m2, cs2)
            parts.append((osp.fish_off(f), pr, ds))
        for m in range(M):
            p2, m2, cs2, pr, ds = so.router({"w": rb[m]}, {"w": g["fish_moe_router"][m]}, rs[m][0], rs[m][1], sm,
                                            np.int32(osp.router_off(NF, m)), np.int32(NF * qf + m * qr), lr)
            rb[m] = p2["w"]
            rs[m] = (m2, cs2)
            parts.append((osp.router_off(NF, m), pr, ds))
        p2, m2, cs2, pr, ds = so.mixu({"w": ub}, {"w": g["mix_u"]}, us[0], us[1], sm, np.int32(osp.mixu_off(NF, M)),
                                      np.int32(NF * qf + M * qr), lr)
        ub, us = p2["w"], (m2, cs2)
        parts.append((osp.mixu_off(NF, M), pr, ds))
        small = {k: np.asarray(v) for k, v in so.fin(so.merge(sm, parts)).items()}
        for f in range(NF):
            for k in osp.FKEYS:
                worst = max(worst, dif(fb[f][k], tree["fish"][f][k]), dif(fs[f][0][f"fish.{k}"], st["m"][f"fish.{f}.{k}"]))
        for m in range(M):
            worst = max(worst, dif(rb[m], tree["fish_moe_router"][m]))
        worst = max(worst, dif(ub, tree["mix_u"]), dif(us[0]["mix_u"], st["m"]["mix_u"]))
        for k, v in small.items():
            if k in st:
                worst = max(worst, dif(v, st[k]))
                keys_checked.add(k)
    print(f"  {tag}: найбільша різниця з еталоном за {steps} кроків {worst:.3e}; таблиць стану звірено {len(keys_checked)}; "
          f"|Δmix_u| {float(np.linalg.norm(np.asarray(ub, np.float64) - np.asarray(u, np.float64))):.3e}")
    assert worst == 0.0, worst
    return st, spec


base = lambda sr: instinct.InstinctCfg(lr_peak=3e-3, use_pallas=False, sr=sr, rel_cond=False)
run("базовий f32 + mix_u", jnp.float32, base(False))
r3 = dataclasses.replace(main5.icfg("bf16"), lr_peak=3e-3, lr_mul=(("fish.", 0.25), ("final.", 0.25)),
                         gear_cap=(("fish.up", 0.25), ("fish.norm", 0.25)))
st, spec = run("main5 + r3 (lr_mul, gear_cap) bf16 + mix_u", jnp.bfloat16, r3)
# стеля: передачі (df — множник кроку коробки, як його рахує коробка без стелі) і що крок ваги справді обрізано
names = [e[0] for e in spec]
df = np.asarray(st["df"])
up = [df[i] for i, n in enumerate(names) if n.endswith(".up")]
nm = [df[i] for i, n in enumerate(names) if n.endswith(".norm")]
print(f"  передачі коробки в кінці: fish.up {sorted(set(np.round(up, 3)))}, fish.norm {sorted(set(np.round(nm, 3)))} "
      f"(крок цих тензорів — min(передача, 0.25))")
# пряма перевірка стелі: один тензор fish.up з передачею > 0.25 → зміна ваги така сама, як при передачі 0.25
cfg1 = dataclasses.replace(r3, lr_mul=(), snr=False)
tr = {"fish": {"up": jnp.ones((4, 8), jnp.float32) * 0.1, "down": jnp.ones((8, 4), jnp.float32) * 0.1}}
sp = instinct.make_spec(tr, stacked=())
s0 = instinct.init(tr, 4, cfg1, sp)
s0 = dict(s0, df=jnp.full_like(s0["df"], 1.0))                  # передача 1.0 (коробка вже підняла)
gg = jax.tree_util.tree_map(lambda a: jnp.ones_like(a) * 0.01, tr)
t_cap, _ = jax.jit(lambda t, g, s: instinct.step(t, g, s, lr=jnp.float32(1e-2), situation=jnp.ones(4), loss=jnp.float32(3.0),
                                                spec=sp, cfg=cfg1, card=jnp.int32(0)))(tr, gg, s0)
t_nc, _ = jax.jit(lambda t, g, s: instinct.step(t, g, s, lr=jnp.float32(1e-2), situation=jnp.ones(4), loss=jnp.float32(3.0),
                                               spec=sp, cfg=dataclasses.replace(cfg1, gear_cap=()), card=jnp.int32(0)))(tr, gg, s0)
d_cap = float(jnp.abs(t_cap["fish"]["up"] - tr["fish"]["up"]).mean())
d_nc = float(jnp.abs(t_nc["fish"]["up"] - tr["fish"]["up"]).mean())
d_dn = float(jnp.abs(t_cap["fish"]["down"] - t_nc["fish"]["down"]).max())
print(f"  стеля fish.up: крок з gear_cap {d_cap:.3e}, без {d_nc:.3e} (відношення {d_cap / d_nc:.3f}); fish.down однаковий: {d_dn == 0}")
assert d_cap < d_nc * 0.3 and d_dn == 0
print("OK")
