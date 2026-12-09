"""Чи почне стовбур після розморожування КОРИСТУВАТИСЯ фішками (а не обходитись без них). CPU, мала модель.

Сценарій як у test_trunk_unfreeze (B): «TPU» (усе вчиться) → «trn» (стовбур заморожений, фішки нові, вчаться лише фішки
+роутер) → розморожування. Варіанти після розморожування (ті самі батчі):
  frozen     — стовбур далі заморожений (еталон);
  plain      — розморожування dry+передача 0 (рекомендація п.18), стовбур отримує звичайний градієнт L_fish;
  bonus_b    — --trunk_fish_bonus b: стовбур ДО фішок отримує градієнт (1+b)·∇L_fish − b·∇L_nofish,
               тобто мінімізує L_fish − b·fish_gain (fish_gain = L_nofish − L_fish). На trn це одна додаткова програма
               хвоста на h стовбура (без фішок) і зважена сума котангенсів у h ПЕРЕД одним беквордом стовбура;
               параметри після фішок (хвіст/голова) — лише ∇L_fish.
  bonus_b_kK — те саме лише кожен K-й крок з вагою b·K (дешевше в K разів).
Міра: fish_gain і L_fish на відкладених батчах (eval) після розморожування.
Запуск: PYTHONIOENCODING=utf-8 python tests/test_unfreeze_fishuse.py [--seeds 3] [--t3 600]"""
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import jax
import jax.numpy as jnp

from memarch_jax import instinct
from trn import opt_split as osp, main5
from trn.trunk_opt import TrunkOpt
import tests.test_trunk_unfreeze as tu

V, d, NF, M = tu.V, tu.d, tu.NF, tu.M
arg = lambda k, dflt, f=float: f(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else dflt
SEEDS = arg("--seeds", 3, int)
T1, T2, T3, NDRY = 500, 300, arg("--t3", 600, int), 24
LR = arg("--lr", 1e-2)
PRE = ("emb", "light_a")                    # параметри стовбура ДО фішок (на trn: emb, light, трос — усе, що дає h)


@jax.custom_vjp
def gscale(h, a):
    return h


gscale.defvjp(lambda h, a: (h, a), lambda a, g: (g * a, jnp.zeros_like(a)))


def forward(trunk, fish, routers, x, fm, ga=1.0):
    """tu.forward з множником внеску фішок fm (1 — як є, 0 — без фішок); ga — множник градієнта, що йде в стовбур
    ЧЕРЕЗ фішки (вхід фішок і роутера), значення вперед ті самі (--trunk_fish_boost: ga = 1+α)."""
    f32 = lambda a: a.astype(jnp.float32)
    xt, xp = x[:, 1:-1], x[:, :-2]
    h = f32(trunk["emb"])[xt] + f32(trunk["emb"])[xp] @ f32(trunk["light_a"][0]["o"]).T
    mlp = lambda h, b: h + jax.nn.relu(tu.rms(h, f32(b["n1"])) @ f32(b["up"]).T) ** 2 @ f32(b["down"]).T * 0.5
    for b in trunk["light_a"]:
        h = mlp(h, b)
    h0 = h
    sg = (lambda a: jax.lax.stop_gradient(a)) if ga == "direct" else (lambda a: a)
    hs = sg(h0)                                # "direct": вхід фішок без градієнта → у стовбур лише прямий (residual) шлях
    gate = jax.nn.softmax(hs @ f32(routers[0]), -1)
    for f in range(NF):
        hf = h if ga != "direct" else sg(h0) + (h - h0)
        z = jax.nn.relu(tu.rms(hf, f32(fish[f]["norm"])) @ f32(fish[f]["down"]).T)
        h = h + fm * gate[..., f:f + 1] * (z @ f32(fish[f]["up"]).T)
    h = mlp(h, trunk["final"][0])
    lg = tu.rms(h, f32(trunk["norm"])) @ f32(trunk["head"]).T
    ce = -jnp.take_along_axis(jax.nn.log_softmax(lg, -1), x[:, 2:][..., None], -1)[..., 0]
    return jnp.mean(ce), jnp.mean(h, (0, 1))


lg_fish = jax.jit(jax.value_and_grad(lambda t, f, r, x, ga: forward(t, f, r, x, 1.0), argnums=(0, 1, 2), has_aux=True))
lg_direct = jax.jit(jax.grad(lambda t, f, r, x: forward(t, f, r, x, 1.0, "direct")[0]))
lg_nofish = jax.jit(jax.value_and_grad(lambda t, f, r, x: forward(t, f, r, x, 0.0)[0], argnums=0))
ev = jax.jit(lambda t, f, r, x: (forward(t, f, r, x, 1.0)[0], forward(t, f, r, x, 0.0)[0]))


def evaluate(data, trunk, fish, routers, n=8):
    lf, ln = [], []  # noqa
    for j in range(n):
        x, _ = data.batch(10 ** 6 + j)
        a, b = ev(trunk, fish, routers, x)
        lf.append(float(a)); ln.append(float(b))
    return float(np.mean(lf)), float(np.mean(ln) - np.mean(lf))


def run(seed, icfg, variants):
    data = tu.Data(seed)
    r = np.random.default_rng(seed)
    trunk = tu.mk_trunk(r, jnp.float32)
    fish, routers = tu.mk_fish(r, jnp.float32)
    tree = {"fish": fish, "fish_moe_router": routers, **trunk}
    spec = instinct.make_spec(tree, stacked=())
    st = instinct.init(tree, d, icfg, spec)
    ref = jax.jit(lambda t, g, s, lr, sit, loss, card: instinct.step(t, g, s, lr=lr, situation=sit, loss=loss, spec=spec,
                                                                     cfg=icfg, card=card))
    for i in range(T1):
        x, k = data.batch(i)
        (l, sit), (gt, gf, gr) = lg_fish({k_: tree[k_] for k_ in trunk}, tree["fish"], tree["fish_moe_router"], x, jnp.float32(1.0))
        tree, st = ref(tree, {"fish": gf, "fish_moe_router": gr, **gt}, st, jnp.float32(LR), sit, l, jnp.int32(k))
    trunk = {k_: tree[k_] for k_ in trunk}
    fish, routers = tu.mk_fish(np.random.default_rng(seed + 77), jnp.float32, zero_down=True)
    so = osp.SplitOpt(fish[0], routers[0], NF, M, d, icfg)
    qf, qr = so.seed_offsets()
    to = TrunkOpt(trunk, icfg, osp.n_tensors(NF, M), d)
    small = so.init_small()
    fs = [so.init_fish(f) for f in fish]
    rs = [so.init_router({"w": w}) for w in routers]

    def step(i, S, tms=None, dry=None, beta=0.0, every=1, boost=0.0, tlr=1.0):
        fish, routers, trunk, small, fs, rs = S
        x, k = data.batch(i)
        on = tms is not None or dry is not None
        (l, sit), (gt, gf, gr) = lg_fish(trunk, fish, routers, x, jnp.float32(1.0))
        if boost and on:
            # --trunk_fish_boost α (як на trn): котангенс у h стовбура (1+α)·dh_повний − α·dh_прямий (dh з хвоста);
            # градієнти фішок/роутера не змінюються
            gd = lg_direct(trunk, fish, routers, x)
            gt = {k_: (jax.tree_util.tree_map(lambda a, c: (1 + boost) * a - boost * c, gt[k_], gd[k_]) if k_ in PRE else gt[k_])
                  for k_ in gt}
        if beta and (tms is not None or dry is not None) and i % every == 0:
            _, gn = lg_nofish(trunk, fish, routers, x)
            b = beta * every
            gt = {k_: (jax.tree_util.tree_map(lambda a, c: (1 + b) * a - b * c, gt[k_], gn[k_]) if k_ in PRE else gt[k_])
                  for k_ in gt}
        lr = jnp.float32(LR)
        sm = {k_: np.asarray(v) for k_, v in so.prep(small, l, sit, lr, jnp.int32(k)).items()}
        parts, fish, routers, fs, rs = [], list(fish), list(routers), list(fs), list(rs)
        for f in range(NF):
            fish[f], m2, c2, pr, ds = so.fish(fish[f], gf[f], *fs[f], sm, np.int32(osp.fish_off(f)), np.int32(f * qf), lr)
            fs[f] = (m2, c2); parts.append((osp.fish_off(f), pr, ds))
        for m in range(M):
            p2, m2, c2, pr, ds = so.router({"w": routers[m]}, {"w": gr[m]}, *rs[m], sm, np.int32(osp.router_off(NF, m)),
                                           np.int32(NF * qf + m * qr), lr)
            routers[m] = p2["w"]; rs[m] = (m2, c2); parts.append((osp.router_off(NF, m), pr, ds))
        if dry is not None:
            dry = to.dry_step(trunk, gt, dry, sm, lr)
        if tms is not None:
            trunk, tms, pr, ds = to.update(trunk, gt, tms, sm, np.int32(NF * qf + M * qr), lr * jnp.float32(tlr))
            parts.append((to.off, pr, ds))
        small = {k_: np.asarray(v) for k_, v in so.fin(so.merge(sm, parts)).items()}
        return float(l), (fish, routers, trunk, small, fs, rs), tms, dry

    S = (fish, routers, trunk, small, fs, rs)
    for i in range(T1, T1 + T2 - NDRY):
        _, S, _, _ = step(i, S)
    out = {}
    for name, (beta, every, *bo) in variants.items():
        boost = bo[0] if bo else 0.0
        decay = bo[1] if len(bo) > 1 else 0          # >0: α лінійно → 0 за decay кроків після розморожування
        tlr = bo[2] if len(bo) > 2 else 1.0          # множник lr стовбура
        S_, dry = S, to.state_zero(trunk, S[3])
        for i in range(T1 + T2 - NDRY, T1 + T2):     # сухі кроки (той самий градієнт, що буде після розморожування)
            _, S_, _, dry = step(i, S_, dry=dry, beta=beta, every=every, boost=boost)
        f_, r_, t_, sm_, fs_, rs_ = S_
        tms = None
        if beta is not None:
            ts = to.set_gear(dry, 0)
            sm_ = {k_: np.asarray(v) for k_, v in TrunkOpt.attach(sm_, ts["cols"]).items()}
            tms = {"m": ts["m"], "cs": ts["cs"]}
        S_ = (f_, r_, t_, sm_, fs_, rs_)
        rec, ls = [evaluate(data, t_, f_, r_)], []
        for j, i in enumerate(range(T1 + T2, T1 + T2 + T3)):
            bj = boost * max(0.0, 1.0 - j / decay) if decay else boost
            l, S_, tms, _ = step(i, S_, tms=tms, beta=beta or 0.0, every=every, boost=bj, tlr=tlr)
            ls.append(l)
            if (j + 1) % 50 == 0:
                rec.append(evaluate(data, S_[2], S_[0], S_[1]))
        out[name] = (np.asarray(rec), np.asarray(ls))
    return out


if __name__ == "__main__":
    tu.HF = arg("--hf", tu.HF, int)
    icfg = dataclasses.replace(main5.icfg("f32"), cards=4)
    V_ = {"frozen": (None, 1), "plain": (0.0, 1)}
    for b in [float(s) for s in (sys.argv[sys.argv.index("--betas") + 1].split(",") if "--betas" in sys.argv
                                 else ["0.1", "0.3", "1.0"])]:
        V_[f"bonus{b:g}"] = (b, 1)
    K = arg("--every", 4, int)
    if K:
        V_[f"bonus0.3_k{K}"] = (0.3, K)
    for a in [float(s) for s in (sys.argv[sys.argv.index("--boosts") + 1].split(",") if "--boosts" in sys.argv
                                 else ["0.5", "1", "3"])]:
        V_[f"boost{a:g}"] = (0.0, 1, a)
    for x in (sys.argv[sys.argv.index("--extra") + 1].split(",") if "--extra" in sys.argv else []):
        k_, a_, dc_, tl_ = x.split(":")                 # назва:α:кроків_спаду:множник_lr_стовбура
        V_[k_] = (0.0, 1, float(a_), int(dc_), float(tl_))
    res = [run(s, icfg, V_) for s in range(SEEDS)]
    print(f"lr {LR}, T3 {T3}, сідів {SEEDS}; eval кожні 50 кроків після розморожування (крок 0 = мить розморожування)")
    for name in V_:
        rec = np.mean([r_[name][0] for r_ in res], 0)
        ls = np.mean([r_[name][1] for r_ in res], 0)
        print(f"  {name:12s} L_fish " + " ".join(f"{v:.4f}" for v in rec[::2, 0]))
        print(f"  {'':12s} fishgain " + " ".join(f"{v:+.4f}" for v in rec[::2, 1]))
        print(f"  {'':12s} L_nofish " + " ".join(f"{v:.4f}" for v in rec[::2, 0] + rec[::2, 1]))
        print(f"  {'':12s} train: пік 1-10 {ls[:10].max():.4f}, сер. 1-20 {ls[:20].mean():.4f}, останні 100 {ls[-100:].mean():.4f}")
    print("OK")
