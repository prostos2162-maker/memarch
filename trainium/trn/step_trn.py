"""Повний крок тренування для Trainium з малих блоків: BlockStep.loss_and_grads → Instinct блоками (opt_split) →
нові ваги. Інтерфейс як у memarch_jax.step: train_step(state, batch) → (state, metrics).

state = {"rest": ваги стовбура/хвоста, "layers": [M × [E × {down, norm, up}]], "routers": [M × (d,E)],
         "opt": {"small": глобальні таблиці Instinct (numpy, малі), "fish": [M × [E × (m, cs)]], "router": [M × (m, cs)]},
         "tau": f32, "step": int}
batch = {"xy": (B,T+1) int32, "prep": dict (induct_raw з хоста), "lr": f32}

Заморожений стовбур (режим старту, рішення 16.11): вчаться лише фішки + роутери. Кожна фішка оновлюється своїм
викликом ОДНОГО спільного блока на ядрі, де живуть її ваги й інерція (ваги й стан Instinct розкладені по ядрах).
Режим «стовбур вчиться» у блоковому Instinct ще не зроблено (стовбур — великі різні тензори; окремий крок порту)."""
import time

import numpy as np
import jax

from . import blockstep as bs
from . import opt_split as osp


def init_state(rest, layers, routers, tau, cfg, icfg, frozen_trunk=True, jit=jax.jit):
    assert frozen_trunk, "блоковий Instinct поки лише для замороженого стовбура"
    M, E = len(layers), len(layers[0])
    opt = osp.SplitOpt(layers[0][0], routers[0], M * E, M, cfg.d, icfg, jit=jit)
    st = {"rest": rest, "layers": layers, "routers": routers, "tau": tau, "step": 0,
          "opt": {"small": opt.init_small(),
                  "fish": [[opt.init_fish(f) for f in l] for l in layers],          # на ядрі своєї фішки
                  "router": [opt.init_router({"w": w}) for w in routers]}}
    return st, opt


def make_train_step(cfg, consts, icfg, opt, frozen_trunk=True, jit=jax.jit, timing=True, grad_norms=True,
                    placement=None, on_phase=None):
    assert frozen_trunk
    block = bs.BlockStep(cfg, consts, frozen_trunk=True, jit=jit, placement=placement, on_phase=on_phase)
    M, E = block.M, block.E
    NF = M * E
    seen = set()
    qf, qr = opt.seed_offsets(None, None)

    def train_step(state, batch):
        t_all = time.perf_counter()
        loss, (tau_new, terms, stats), grads, sit, tm = block.loss_and_grads(
            state["rest"], state["layers"], state["routers"], batch["xy"], batch["prep"], state["tau"], timing=timing)
        metrics = {"loss": loss, "terms": terms, "stats": stats}
        if grad_norms:
            metrics["gnorm"] = bs.grad_norms(grads)
        t0 = time.perf_counter()
        so = state["opt"]
        lr = batch["lr"]
        small = opt.prep(so["small"], loss, sit, lr, np.int32(batch.get("card", 0)))
        small = {k: np.asarray(v) for k, v in small.items()}          # малі таблиці → хост (їдуть на кожне ядро)
        new_l, new_fs, parts = [], [], []
        for m in range(M):                                            # виклики асинхронні: ядра працюють паралельно
            row_l, row_s = [], []
            for e in range(E):
                mi, cs = so["fish"][m][e]
                off = np.int32(osp.fish_off(m * E + e))
                p2, m2, cs2, pr, ds = opt.fish(state["layers"][m][e], grads["layers"][m][e], mi, cs, small, off,
                                               np.int32((m * E + e) * qf), lr)
                row_l.append(p2)
                row_s.append((m2, cs2))
                parts.append((int(off), pr, ds))
            new_l.append(row_l)
            new_fs.append(row_s)
        new_r, new_rs = [], []
        for m in range(M):
            mi, cs = so["router"][m]
            off = np.int32(osp.router_off(NF, m))
            p2, m2, cs2, pr, ds = opt.router({"w": state["routers"][m]}, {"w": grads["routers"][m]}, mi, cs, small,
                                             off, np.int32(NF * qf + m * qr), lr)
            new_r.append(p2["w"])
            new_rs.append((m2, cs2))
            parts.append((int(off), pr, ds))
        small = opt.merge(small, parts)                               # тут чекаємо всі ядра (таблиці → хост)
        small = {k: np.asarray(v) for k, v in opt.fin(small).items()}
        if timing:
            jax.block_until_ready((new_l, new_r))
        t_opt = time.perf_counter() - t0
        if on_phase is not None:
            on_phase("opt", t_opt, "opt" not in seen)
            seen.add("opt")
        out = dict(state, layers=new_l, routers=new_r, tau=tau_new, step=state["step"] + 1,
                   opt={"small": small, "fish": new_fs, "router": new_rs})
        if tm is not None:
            metrics["phase_s"] = dict(tm.asdict(), opt=t_opt, total=time.perf_counter() - t_all)
        return out, metrics

    train_step.block = block
    return train_step
