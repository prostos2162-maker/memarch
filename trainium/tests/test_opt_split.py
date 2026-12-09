"""Instinct малими блоками (trn/opt_split.py) == instinct.step над тим самим деревом (кожна фішка — окрема вага).
5 кроків з випадковими градієнтами (зі сплеском і зміною картки): ваги, інерція m, cs і ВСІ таблиці стану мають
збігатись побітово. Набори: базовий f32; базовий bf16 зі стохастичним округленням; НАБІР ГОЛОВНОГО ПРОГОНУ (main5:
snr, коробка передач, картка за видом кроку, lr_mul, culprit=ema, g_max) у bf16.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_opt_split.py"""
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


def run(tag, dt, icfg):
    r = np.random.default_rng(0)
    mk = lambda *s: jnp.asarray(r.standard_normal(s).astype(np.float32) * 0.1).astype(dt)
    fish = [{"down": mk(HF, d), "norm": (1 + mk(d)).astype(dt), "up": mk(d, HF)} for _ in range(NF)]
    routers = [mk(d, E) for _ in range(M)]
    so = osp.SplitOpt(fish[0], routers[0], NF, M, d, icfg)        # (вимикає GB_PRE, якщо є коробка — до еталона)
    # --- еталон: одне дерево, один instinct.step (імена fish.N.down … — ті самі правила за іменем, що в блоці)
    tree = {"fish": fish, "fish_moe_router": routers}
    spec = instinct.make_spec(tree, stacked=())
    assert len(spec) == osp.n_tensors(NF, M)
    st = instinct.init(tree, d, icfg, spec)
    ref_step = jax.jit(lambda t, g, s, lr, sit, loss, card: instinct.step(
        t, g, s, lr=lr, situation=sit, loss=loss, spec=spec, cfg=icfg, card=card if icfg.card_by_kind else None))
    small = so.init_small()
    qf, qr = so.seed_offsets()
    fs = [so.init_fish(f) for f in fish]
    rs = [so.init_router({"w": w}) for w in routers]
    fb, rb = list(fish), list(routers)
    worst, keys_checked = 0.0, set()
    dif = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())
    for it in range(5):
        scale = 0.01 * (30.0 if it == 3 else 1.0)                  # крок 3 — сплеск градієнта (коробка передач реагує)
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
        small = {k: np.asarray(v) for k, v in so.fin(so.merge(sm, parts)).items()}
        for f in range(NF):
            for k in osp.FKEYS:
                worst = max(worst, dif(fb[f][k], tree["fish"][f][k]), dif(fs[f][0][f"fish.{k}"], st["m"][f"fish.{f}.{k}"]))
                if f"fish.{f}.{k}" in st["cs"]:
                    worst = max(worst, dif(fs[f][1][f"fish.{k}"], st["cs"][f"fish.{f}.{k}"]))
        for m in range(M):
            worst = max(worst, dif(rb[m], tree["fish_moe_router"][m]),
                        dif(rs[m][0]["fish_moe_router"], st["m"][f"fish_moe_router.{m}"]))
        for k, v in small.items():
            if k in st:
                worst = max(worst, dif(v, st[k]))
                keys_checked.add(k)
    gi = np.asarray(st["gidx"]).tolist() if "gidx" in st else None
    print(f"  {tag}: найбільша різниця з еталоном за 5 кроків {worst:.3e}; таблиць стану звірено {len(keys_checked)}"
          + (f"; передачі в кінці {sorted(set(gi))}" if gi else ""))
    assert worst == 0.0, worst
    return keys_checked


base = lambda sr: instinct.InstinctCfg(lr_peak=3e-3, use_pallas=False, sr=sr, rel_cond=False)
run("базовий f32", jnp.float32, base(False))
run("базовий bf16+SR", jnp.bfloat16, base(True))
ks = run("набір main5 bf16", jnp.bfloat16, dataclasses.replace(main5.icfg("bf16"), lr_peak=3e-3))
assert {"rel", "gain", "dv", "df", "gidx", "gcalm", "snr_v", "snr_f", "rel_avg", "seed_t"} <= ks, ks
print("OK")
